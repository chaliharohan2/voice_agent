"""Reply-language decision for Thailand, Malaysia and the Gulf on labelled messages, asked from Qwen two at a time.
    ../voice_agent_cascade/.venv/bin/python intl/checks/decide.py [country ...]      prints the misses"""
import asyncio, sys
from pathlib import Path
import httpx
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "frontend"))
from agent import markets, reply_language as rl
from agent.config import Settings
# (current language, or "-" for the caller's first message; message as the recognizer may write it; right reply language)
CASES = {
 "th": [("th","อยากคืน Air frier ค่ะ ของมาถึงแล้วเสียหาย","th"),("-","สวัสดีค่ะ ออเดอร์หูฟังของฉันอยู่ที่ไหนแล้วคะ","th"),("th","my parcel is damaged","en"),("th","can you tell me your return policy in english please","en"),
        ("th","โอเคค่ะ","th"),("en","โอเค","en"),("en","okay","en"),("en","ขอบคุณค่ะ","en"),("en","แล้วจะได้เงินคืนเมื่อไหร่คะ","th"),("th","ช่วย cancel order smart watch ให้หน่อย","th"),("en","ช่วย cancel order smart watch ให้หน่อย","th"),
        ("th","พลีส แคนเซิล มาย ออเดอร์","en"),("th","ธนุเทลมีย Return policy inclis Please","en"),("-","hello","en"),("-","ฮัลโหล ครับ","th"),("th","yes","th"),("th","refund","th"),("en","พูดภาษาไทยได้ไหม","th"),("th","do you speak english","en"),
        ("th","refund เข้าหรือยังคะ","th"),("th","I want to buy a robot vacuum","en"),("en","where is my order","en"),("th","หนึ่งสองสามสี่","th"),("en","ใช่ค่ะ","en"),("en","อยากได้ robot vacuum หนึ่งเครื่องค่ะ","th"),("th","มี air fryer รุ่นไหน on sale บ้างคะ","th")],
 "my": [("ms","Saya nak pulangkan air fryer, sampai-sampai dah rosak","ms"),("-","Hai, order headphone saya dah sampai mana?","ms"),("ms","my parcel is damaged","en"),("ms","Can you tell me your return policy in English please?","en"),
        ("ms","okay boleh","ms"),("en","ya","en"),("en","okay","en"),("en","terima kasih","en"),("en","bila duit refund saya masuk?","ms"),("ms","tolong cancel order smart watch saya","ms"),("en","tolong cancel order smart watch saya","ms"),
        ("ms","Can I cancel my order lah","en"),("-","hello","en"),("-","helo, selamat pagi","ms"),("ms","yes","ms"),("ms","refund","ms"),("en","boleh cakap Melayu tak","ms"),("ms","do you speak english","en"),("ms","refund dah masuk ke belum","ms"),
        ("ms","I want to buy a robot vacuum","en"),("en","where is my order","en"),("ms","satu dua tiga empat","ms"),("en","betul","en"),("ms","saya ingin membatalkan pesanan jam tangan saya","ms"),("en","ada jual robot vacuum tak? nak satu","ms"),("ms","air fryer yang mana tengah on sale sekarang?","ms")],
 "gulf": [("ar","أبي أرجع ال air fryer، وصلني خربان","ar"),("-","هلا، وين وصل طلب السماعات؟","ar"),("ar","my parcel is damaged","en"),("ar","Can you tell me your return policy in English please?","en"),
        ("ar","إي تمام","ar"),("en","أوكي","en"),("en","okay","en"),("en","مشكورة","en"),("en","متى يرجع لي المبلغ؟","ar"),("ar","كنسل order الساعة الذكية","ar"),("en","أبي أسوي cancel حق ال order","ar"),
        ("ar","بليز كانسل ماي أوردر","en"),("-","hello","en"),("-","السلام عليكم","ar"),("ar","yes","ar"),("ar","refund","ar"),("en","تتكلمين عربي؟","ar"),("ar","do you speak english","en"),("ar","ال refund وصل ولا لا؟","ar"),
        ("ar","I want to buy a robot vacuum","en"),("en","where is my order","en"),("ar","واحد اثنين ثلاثة أربعة","ar"),("en","نعم","en"),("en","عندكم robot vacuum؟ أبي واحد","ar"),("ar","أي air fryer عليه on sale الحين؟","ar"),("ar","وير إز ماي أوردر","en")],
}
TALK = {"th": ("สวัสดีค่ะ วันนี้มีอะไรให้ช่วยไหมคะ?", "ออเดอร์ของฉันถึงไหนแล้วคะ", "พัสดุจะถึงพรุ่งนี้ค่ะ มีอะไรให้ช่วยอีกไหมคะ?"), "ms": ("Hai, apa yang boleh saya bantu hari ini?", "Order saya dah sampai mana?", "Barang awak sampai esok. Ada apa-apa lagi?"),
        "ar": ("هلا، شلون أقدر أساعدك اليوم؟", "وين وصل طلبي؟", "طلبك بيوصل باجر. تبي شي ثاني؟"), "en": ("Hi, how can I help you today?", "Where is my order?", "It arrives tomorrow. Anything else?")}
async def main():
    s = Settings(); gate = asyncio.Semaphore(2)
    async with httpx.AsyncClient(base_url=s.llm_url.rstrip("/"), headers={"Authorization": f"Bearer {s.llm_api_key}"}, timeout=30) as c:
        for country in sys.argv[1:] or CASES:
            rules = {"system": markets.DECISION[country], "languages": markets.MARKETS[country]["languages"]}; home = markets.MARKETS[country]["home"]
            async def one(cur, text, want):
                talk = TALK[home if cur == "-" else cur]; hist = [("Agent", talk[0])] + ([] if cur == "-" else [("Caller", talk[1]), ("Agent", talk[2])])
                now = home if cur == "-" else cur
                async with gate: r = await c.post("/chat/completions", json=rl.payload(s.llm_model, hist, now, text, rules))
                r.raise_for_status(); a = r.json()["choices"][0]["message"]["content"]
                return rl.parse(a, now, rules) == want, cur, text, want, a
            rows = await asyncio.gather(*[one(*x) for x in CASES[country]])
            print(f"{country}: {sum(r[0] for r in rows)}/{len(rows)} right")
            for ok, cur, text, want, a in rows:
                if not ok: print(f"   [{cur}] {text}  wanted {want}  got: {a}")
asyncio.run(main())
