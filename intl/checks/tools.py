"""Does the agent look things up after promising to, and does it say the store's own numbers? Typed requests through the real call code (LLM and tools, no sound).
    ../voice_agent_cascade/.venv/bin/python intl/checks/tools.py [country ...] [--runs 5] [--show]"""
import asyncio, json, re, sys, tempfile, dataclasses, logging
from pathlib import Path
import httpx
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "frontend")); sys.dont_write_bytecode = True
from agent import session as S, session_log
from agent.config import Settings
from store import db
logging.disable(logging.INFO)
ASK = {"in": ["Where is my headphones order?", "I want to return the air fryer, it arrived damaged.", "मेरा headphones का order कहाँ है?", "Cancel my smart watch order."],
       "th": ["ออเดอร์หูฟังของฉันอยู่ที่ไหนแล้วคะ", "อยากคืน air fryer ค่ะ ของมาถึงแล้วเสียหาย", "มีหุ่นยนต์ดูดฝุ่นไหมคะ", "ช่วย cancel order smart watch ให้หน่อยค่ะ"],
       "my": ["Order headphone saya dah sampai mana?", "Saya nak pulangkan air fryer, sampai-sampai dah rosak.", "Ada jual robot vacuum tak?", "Tolong cancel order smart watch saya."],
       "gulf": ["وين وصل طلب السماعات؟", "أبي أرجع ال air fryer، وصلني خربان.", "عندكم robot vacuum؟", "كنسل طلب الساعة الذكية."]}
from agent import markets as _m   # South Africa: the suggestions on its page, without the English translations
for _k, _v in _m.MARKETS.items():
    if _k.startswith("za-"):
        ASK[_k] = [t.split("  (")[0].strip("“”") for t in _v["suggestions"][:4]]
args = sys.argv[1:]; runs = int(args[args.index("--runs") + 1]) if "--runs" in args else 5; show = "--show" in args
countries = [a for a in args if a in ASK] or list(ASK)
VAD = S.SileroVAD()
class Quiet:                                     # a client that only listens
    query_params = {}
    async def send_text(self, _): pass
    async def send_bytes(self, _): pass
NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")
def wrong(reply, given):
    """Numbers in the reply that the store did not give. Digits with spaces (4 1 2 7) count as one number."""
    flat = lambda t: {float(x.replace(",", "")) for x in NUM.findall(re.sub(r"(?<=\d) (?=\d)", "", t))}
    return sorted(flat(reply) - flat(given))
async def ask(llm, gate, country, text):
    with tempfile.TemporaryDirectory() as tmp:
        settings = dataclasses.replace(Settings(), db_path=Path(tmp) / "store.db"); db.ensure_seeded(settings.db_path); session_log.SESSIONS = Path(tmp)
        s = S.VoiceSession(Quiet(), settings, VAD, None, llm); s._set_country(country); s.customer = S.account_snapshot(s.conn, 1)["customer"]; s.tools = S.StoreTools(s.conn, 1)
        async def mute(turn):
            while await turn.speech.get() is not None: pass
        s._speaker = mute
        s.messages = [{"role": "system", "content": S.build_instructions("Maya Patel", market=country)}, {"role": "assistant", "content": s._phrase("greeting").format(first="Maya", agent="Juno", store="Juniper Lane")}]
        async with gate: t = s._begin_turn("text"); await s._run_turn(t, text=text)
        given = " ".join(m["content"] for m in s.messages if m["role"] == "tool")
        s._close_db(); return t.tool_calls, t.text, wrong(t.text, given)
async def main():
    s = Settings(); gate = asyncio.Semaphore(2)
    async with httpx.AsyncClient(base_url=s.llm_url.rstrip("/"), headers={"Authorization": f"Bearer {s.llm_api_key}"}, timeout=60) as llm:
        for c in countries:
            for text in ASK[c]:
                r = await asyncio.gather(*[ask(llm, gate, c, text) for _ in range(runs)])
                said = sum(bool(NUM.search(reply)) for _, reply, _ in r)
                print(f"{c} {sum(bool(t) for t, _, _ in r)}/{runs} looked it up, {said} with numbers, {sum(bool(w) for _, _, w in r)} with a wrong number: {text}")
                for t, reply, w in r:
                    if show or not t or w: print("     ", t, w or "", reply[:400])
asyncio.run(main())
