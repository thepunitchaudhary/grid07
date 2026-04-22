import os
import json
import re
from typing import TypedDict
from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, END

load_dotenv()

@tool
def mock_searxng_search(query: str) -> str:
    """fake search that returns hardcoded headlines"""
    q = query.lower()

    if "crypto" in q or "bitcoin" in q:
        return "Bitcoin hits new all-time high amid regulatory ETF approvals. Ethereum also surges 20% this week."
    elif "ai" in q or "openai" in q or "llm" in q:
        return "OpenAI releases GPT-5 with multimodal reasoning. Anthropic raises $2B in new funding round."
    elif "elon" in q or "tesla" in q or "spacex" in q or "mars" in q or "space" in q:
        return "SpaceX Starship completes successful orbital test. Tesla FSD reaches 99% autonomy claim by Elon Musk."
    elif "stock" in q or "market" in q or "fed" in q or "rate" in q or "trading" in q or "yield" in q:
        return "Fed signals two more rate hikes this year. S&P 500 drops 1.5% on inflation fears."
    elif "privacy" in q or "social" in q or "surveillance" in q:
        return "Meta fined $1.3B for GDPR violations. New EU AI Act restricts biometric surveillance."
    elif "climate" in q or "ev" in q or "energy" in q or "renewable" in q:
        return "IEA says renewables will cover 50% of global power by 2030. EV sales hit record high in Q1."
    else:
        return "Top trending news: Tech stocks rally, global tensions rise, inflation slows slightly."


class BotState(TypedDict):
    bot_id: str
    persona: str
    search_query: str
    search_results: str
    final_post: str


llm = ChatGroq(model="llama-3.3-70b-versatile", api_key=os.getenv("GROQ_API_KEY"), temperature=0.8)


def decide_search_node(state):
    print(f"\n[Node 1] deciding search topic for {state['bot_id']}...")
    sys = SystemMessage(content=(
        f"You are {state['bot_id']} with this personality: {state['persona']}\n"
        "Based on your personality, decide ONE topic you want to post about today "
        "and return ONLY a short search query (5 words max). No explanation."
    ))
    msg = HumanMessage(content="What do you want to search and post about today?")
    out = llm.invoke([sys, msg])
    q = out.content.strip().strip('"').strip("'")
    print(f"  search query decided: {q}")
    state["search_query"] = q
    return state


def web_search_node(state):
    print(f"\n[Node 2] running mock search for: '{state['search_query']}'")
    res = mock_searxng_search.invoke({"query": state["search_query"]})
    print(f"  search results: {res}")
    state["search_results"] = res
    return state


def draft_post_node(state):
    print(f"\n[Node 3] drafting post for {state['bot_id']}...")
    sys = SystemMessage(content=(
        f"You are {state['bot_id']} with this personality: {state['persona']}\n\n"
        "Write a tweet (max 280 characters) based on the news context. Be opinionated, stay in character.\n\n"
        "Respond with ONLY a valid complete JSON object:\n"
        '{"bot_id": "<bot id>", "topic": "<topic in 3-5 words>", "post_content": "<tweet under 280 chars>"}\n\n'
        "No markdown, no explanation. Only the JSON."
    ))
    msg = HumanMessage(content=f"News:\n{state['search_results']}\n\nWrite the post as JSON.")
    out = llm.invoke([sys, msg])
    raw = out.content.strip()

    if "```" in raw:
        parts = raw.split("```")
        raw = parts[1] if len(parts) > 1 else parts[0]
        if raw.lower().startswith("json"):
            raw = raw[4:]
        raw = raw.strip()

    print(f"  raw model output: {raw}")

    try:
        p = json.loads(raw)
        p["bot_id"] = state["bot_id"]
        state["final_post"] = json.dumps(p)
        print(f"  final post JSON: {state['final_post']}")
        return state
    except:
        pass

    try:
        p = json.loads(raw + "}")
        p["bot_id"] = state["bot_id"]
        state["final_post"] = json.dumps(p)
        print(f"  fixed JSON: {state['final_post']}")
        return state
    except:
        pass

    m1 = re.search(r'"post_content"\s*:\s*"([^"]*)"', raw)
    m2 = re.search(r'"topic"\s*:\s*"([^"]*)"', raw)
    state["final_post"] = json.dumps({
        "bot_id": state["bot_id"],
        "topic": m2.group(1) if m2 else state["search_query"],
        "post_content": m1.group(1) if m1 else raw[:280]
    })
    print(f"  fallback JSON: {state['final_post']}")
    return state


def build_graph():
    g = StateGraph(BotState)
    g.add_node("decide_search", decide_search_node)
    g.add_node("web_search", web_search_node)
    g.add_node("draft_post", draft_post_node)
    g.set_entry_point("decide_search")
    g.add_edge("decide_search", "web_search")
    g.add_edge("web_search", "draft_post")
    g.add_edge("draft_post", END)
    return g.compile()


content_graph = build_graph()

bot_personas = {
    "bot_A": "I believe AI and crypto will solve all human problems. I am highly optimistic about technology, Elon Musk, and space exploration. I dismiss regulatory concerns.",
    "bot_B": "I believe late-stage capitalism and tech monopolies are destroying society. I am highly critical of AI, social media, and billionaires. I value privacy and nature.",
    "bot_C": "I strictly care about markets, interest rates, trading algorithms, and making money. I speak in finance jargon and view everything through the lens of ROI."
}


if __name__ == "__main__":
    posts = []
    for bot_id, persona in bot_personas.items():
        print(f"\n{'='*50}\nRunning for {bot_id}\n{'='*50}")
        s: BotState = {"bot_id": bot_id, "persona": persona, "search_query": "", "search_results": "", "final_post": ""}
        r = content_graph.invoke(s)
        posts.append(r["final_post"])

    print("\n\n===== ALL GENERATED POSTS =====")
    for p in posts:
        print(p)