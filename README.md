# AI Weekly Report

מערכת אוטומטית שסורקת מקורות AI חינמיים, מסכמת עם Claude, ושולחת דוח שבועי ביום חמישי במייל (HTML + גרסת טקסט).

## מבנה

| קובץ | תפקיד |
|------|--------|
| `scraper.py` | RSS, HN, ArXiv, Reddit, HF Papers, X (Nitter RSS) |
| `summarizer.py` | סיכום מובנה עם Claude |
| `model_selection.py` | גילוי ובחירת מודל אוטומטית, fallback וניסיונות חוזרים |
| `sender.py` | Gmail SMTP (ניסיונות חוזרים, מניעת כפילויות) |
| `main.py` | תזמור |
| `config.py` | הגדרות ו-URLs |

## הרצה מקומית

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

export ANTHROPIC_API_KEY="..."
export GMAIL_USER="you@gmail.com"
export GMAIL_APP_PASSWORD="xxxx xxxx xxxx xxxx"
export ADMIN_EMAIL="you@gmail.com"
export EMAIL_RECIPIENT="you@gmail.com"  # אופציונלי
export REPORT_DELIVERY="admin_only"     # בדיקה: הדוח נשלח רק ל-ADMIN_EMAIL

python main.py
```

## בחירת מודל

כברירת מחדל המודל נבחר אוטומטית בכל ריצה: רשימת המודלים נשלפת מ-Models API, ונבחר מודל ה-Sonnet היציב (active) החדש ביותר לפי תאריך שחרור. אם מודל מוחזר עם 404 / retired במהלך הריצה, המערכת עוברת למודל התואם הבא. המודל האחרון שהצליח נשמר בענף `model-state`, וכשהמודל משתנה נשלחת התראה ל-`ADMIN_EMAIL` בלבד.

הגדרות אופציונליות (GitHub → Settings → Variables):

| משתנה | ברירת מחדל | תיאור |
|--------|-------------|--------|
| `ANTHROPIC_MODEL` | ריק (אוטומטי) | מודל מועדף; אם אינו זמין נעשה fallback אוטומטי |
| `ANTHROPIC_MODEL_STRICT` | `false` | `true` = רק המודל שהוגדר, בלי fallback |
| `ANTHROPIC_ALLOWED_LINES` | `sonnet` | משפחות מותרות, למשל `sonnet,opus` |
| `ANTHROPIC_PRICING_JSON` | ריק | `{"model-id": {"input": 2, "output": 10}}` ($ ל-MTok) להערכת עלות בלוג |

## GitHub Actions

תזמון: `0 5 * * 4` — חמישי 08:00 שעון ישראל (UTC+3).

ניתן להריץ ידנית: **Actions → AI Weekly Report → Run workflow**. בהרצה ידנית ברירת המחדל היא `admin_only` (הדוח נשלח רק ל-`ADMIN_EMAIL`); שליחה לרשימת התפוצה דורשת לבחור `production`.

במקרה של כשלון בריצה נשלחת התראת מייל רק ל־`ADMIN_EMAIL` (לא לכל רשימת הנמענים).
