import gradio as gr
from dotenv import load_dotenv

# Load secrets (OPENAI_API_KEY, TD_API_KEY, etc.)
load_dotenv("../.secrets")

from services.guardrails import should_refuse
from services.stocks_service import stock_summary          # Service 1 (Twelve Data, last close)
from services.semantic_service import search_topk          # Service 2 (Chroma semantic search)
from services.tools_service import chat_tools              # Service 3 (slingshot via Twelve Data)

SYSTEM_PERSONA = "You are a calm finance copilot. Be concise and practical."

HELP_TEXT = (
    "I can do:\n"
    "• Stock prices: `stock AAPL`, `quote MSFT`\n"
    "• News search: `google ai news`, `find headlines on Google Cloud`, `what recent news mentions antitrust?`\n"
    "• Slingshot tool: `slingshot AAPL start 2024-10-03`\n"
)

NEWS_KEYWORDS = {
    "news","headline","headlines","article","articles","story","stories",
    "report","reports","coverage","press","press release","finance news",
    "google","alphabet","googl"  # your corpus is Google-specific
}

def is_semantic_intent(text: str) -> bool:
    t = text.lower()
    # 1) Explicit “news/search/find/show …” phrasing
    if t.startswith(("news ", "search ", "find ", "show ")):
        return True
    # 2) Contains any news keywords
    if any(k in t for k in NEWS_KEYWORDS):
        # and looks like an info request (question mark or verbs like 'show/find/tell')
        if "?" in t or any(v in t for v in ["show", "find", "tell", "what", "which", "latest", "recent"]):
            return True
    # 3) Fallback: very short queries like "google ai news"
    words = t.split()
    if len(words) <= 6 and any(k in t for k in NEWS_KEYWORDS):
        return True
    return False

def router(user: str, history):
    refusal = should_refuse(user)
    if refusal:
        return refusal

    low = user.lower().strip()

    # --- Service 3 first (tools: slingshot/ema) ---
    if low.startswith("tool:") or any(k in low for k in ["slingshot", "ema4", "ema 4", "ema-4"]):
        return "🧮 " + chat_tools(user)

    # --- Service 2 (semantic) 
    if is_semantic_intent(low):
        q = user  # use the whole message as the query
        docs = search_topk(q, k=3)
        if not docs:
            return "📰 No matches."
        lines = []
        for d in docs:
            md = d.metadata or {}
            date = md.get("date", "")
            head = md.get("headline", "(no title)")
            url  = md.get("url", "")
            snippet = (d.page_content or "").strip()
            if len(snippet) > 220:
                snippet = snippet[:220] + "…"
            lines.append(f"{date} · {head}\n{snippet}\n{url}")
        return "📰 Top matches:\n\n" + "\n\n".join(lines)

    # --- Service 1 (explicit only) ---
    if low.startswith("stock ") or low.startswith("quote "):
        return "📈 " + stock_summary(user)

    return HELP_TEXT

with gr.Blocks(title="Finance Copilot") as demo:
    gr.Markdown("# 💬 Finance Copilot\n*Stocks, news search, and buy signal tool.*")
    chat = gr.ChatInterface(
        fn=router,
        chatbot=gr.Chatbot(height=480, type="messages"),
        title="Finance Copilot",
        theme="soft",
    )

if __name__ == "__main__":
    demo.launch()
