# AI Weekly Report

מערכת אוטומטית שסורקת מקורות AI חינמיים, מסכמת עם Claude, ושולחת דוח שבועי ביום חמישי במייל (HTML + גרסת טקסט).

## מבנה

| קובץ | תפקיד |
|------|--------|
| `scraper.py` | RSS, HN, ArXiv, HF Papers, Reddit (API רשמי, אופציונלי) |
| `summarizer.py` | סיכום מובנה עם Claude + ולידציה |
| `model_selection.py` | גילוי ובחירת מודל אוטומטית, fallback וניסיונות חוזרים |
| `report_store.py` | שמירת הדוח המאומת (HTML/JSON/TXT) לפני שליחה, מניעת שליחה כפולה |
| `sender.py` | Gmail SMTP (אימות, ניסיונות חוזרים, מניעת כפילויות) |
| `run_summary.py` | סיכום ריצה ל-GitHub Actions Job Summary |
| `main.py` | תזמור ומצבי הרצה |

זרימה: בחירת מודל → סריקה → יצירת דוח → ולידציה → **שמירת הדוח** → שמירת מצב המודל → שליחה. כשל במייל לא מאבד את הדוח: הוא נשמר כ-artifact וניתן לשלוח אותו מחדש.

## מצבי הרצה (Actions → AI Weekly Report → Run workflow)

| מצב | מה קורה |
|------|---------|
| `admin_only` (ברירת מחדל בהרצה ידנית) | דוח מלא, נשלח רק ל-`ADMIN_EMAIL` |
| `generate_only` | דוח מלא, נשמר כ-artifact בלבד, בלי מייל |
| `email_test` | מייל בדיקה קצר ל-`ADMIN_EMAIL` בלבד, בלי סריקה ובלי Claude |
| `resend_admin` | שליחה חוזרת של דוח שמור ל-`ADMIN_EMAIL` (ריק = הדוח האחרון; או `source_run_id`) |
| `production` | דוח מלא לרשימת התפוצה. רק בבחירה מפורשת. הריצה המתוזמנת משתמשת בו |

תזמון: `0 5 * * 4` (חמישי 08:00 שעון ישראל בקיץ). כל ריצה מציגה סיכום (מקורות, מודל, טוקנים, ולידציה, artifact, סטטוס מייל, משך) בעמוד הריצה. הדוח נשמר כ-artifact בשם `weekly-report` למשך 30 יום (`report.html` לצפייה).

ריצת `production` חוזרת לאותה תקופה לא תשלח שוב לרשימת התפוצה (יומן שליחות בענף `model-state`).

## GitHub Secrets

| Secret | חובה | תיאור |
|--------|------|--------|
| `ANTHROPIC_API_KEY` | כן | מפתח Anthropic |
| `GMAIL_USER` | כן | כתובת ה-Gmail המלאה של השולח |
| `GMAIL_APP_PASSWORD` | כן | App Password של אותו חשבון (16 אותיות) |
| `EMAIL_RECIPIENT` | כן | רשימת התפוצה, מופרדת בפסיקים |
| `ADMIN_EMAIL` | כן | מקבל דוחות בדיקה והתראות כשל |
| `REDDIT_CLIENT_ID` / `REDDIT_CLIENT_SECRET` | לא | Reddit API רשמי; בלעדיהם Reddit מדולג |

## משתנים אופציונליים (Settings → Variables)

| משתנה | ברירת מחדל | תיאור |
|--------|-------------|--------|
| `ANTHROPIC_MODEL` | ריק (אוטומטי) | מודל מועדף; אם אינו זמין נעשה fallback אוטומטי |
| `ANTHROPIC_MODEL_STRICT` | `false` | `true` = רק המודל שהוגדר, בלי fallback |
| `ANTHROPIC_ALLOWED_LINES` | `sonnet` | משפחות מותרות, למשל `sonnet,opus` |
| `ANTHROPIC_PRICING_JSON` | ריק | `{"model-id": {"input": 2, "output": 10}}` ($ ל-MTok) להערכת עלות |
| `X_SOURCES_ENABLED` | `false` | X דרך Nitter (המראות הציבוריות כבויות כרגע) |

## בחירת מודל

בכל ריצה נשלפת רשימת המודלים מ-Models API ונבחר מודל ה-Sonnet היציב החדש ביותר לפי תאריך שחרור. מודל שהוצא משימוש (404) מוחלף אוטומטית במודל התואם הבא; מודל שלא תומך ב-`tool_choice` מאולץ עובר ל-`auto`. Opus/Haiku רק אם הוגדרו. המודל האחרון שהצליח נשמר גם אם המייל נכשל; שינוי מודל מדווח ל-`ADMIN_EMAIL`.

## פתרון תקלות

- **`Gmail rejected the SMTP credentials (535 5.7.8 ...)`**: Gmail דחה את הסיסמה. צור App Password חדש ב-https://myaccount.google.com/apppasswords (דורש אימות דו-שלבי), עדכן את `GMAIL_APP_PASSWORD`, ודא ש-`GMAIL_USER` הוא אותו חשבון. בדוק עם `email_test`.
- **`SMTPServerDisconnected` בשלב login**: כך Gmail מגיב לסיסמה שנדחתה. ראה הסעיף הקודם.
- **המייל נכשל אבל הדוח נוצר**: הורד את `weekly-report` מעמוד הריצה, או הרץ `resend_admin` אחרי תיקון המייל.
- **`Insufficient source coverage`**: פחות מ-`MIN_SUCCESSFUL_SOURCES` (ברירת מחדל 4) מקורות הצליחו; הדוח לא נוצר ונשלחה התראה לאדמין.
- **`Model selection failed`**: אין מודל Sonnet זמין או שהמפתח נדחה. בדוק את `ANTHROPIC_API_KEY` ואת ההגדרות למעלה.

## הרצה מקומית

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export ANTHROPIC_API_KEY="..." GMAIL_USER="you@gmail.com" GMAIL_APP_PASSWORD="xxxx xxxx xxxx xxxx"
export ADMIN_EMAIL="you@gmail.com" REPORT_DELIVERY="generate_only"
python main.py
python -m unittest test_*.py
```
