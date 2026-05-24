"""Minimal web app for Arabic hadith contextual meaning selection."""

from __future__ import annotations

from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs

from corpus_loader import load_local_corpus_records, summarize_corpus
from data_loader import load_lexical_inventory
from retriever import HadithMeaningRetriever

BASE_DIR = Path(__file__).resolve().parent.parent
INVENTORY_PATH = BASE_DIR / "data" / "lexical_inventory.json"
if not INVENTORY_PATH.exists():
    INVENTORY_PATH = BASE_DIR / "data" / "word_meanings.json"
CORPORA_DIR = BASE_DIR / "data" / "corpora"

retriever = HadithMeaningRetriever(load_lexical_inventory(INVENTORY_PATH))
corpus_summary = summarize_corpus(load_local_corpus_records(CORPORA_DIR))


def render_page(
    hadith_text: str = "",
    target_word: str = "",
    error_message: str = "",
    analysis_result=None,
) -> str:
    summary_items = "\n".join(
        f"<li>{escape(dataset_name)}: {count}</li>"
        for dataset_name, count in corpus_summary["datasets"].items()
    )
    book_items = "\n".join(
        f"<li>{escape(book_name)}: {count}</li>"
        for book_name, count in list(corpus_summary["books"].items())[:12]
    )

    if analysis_result is not None:
        meanings_html = "\n".join(
            f"""
            <tr>
                <td>{escape(candidate.lemma)}</td>
                <td>{escape(candidate.meaning)}</td>
                <td>{escape(candidate.source)}</td>
                <td>{escape(candidate.domain or '-')}</td>
                <td>{candidate.similarity_score:.4f}</td>
                <td>{candidate.final_score:.4f}</td>
            </tr>
            """
            for candidate in analysis_result.candidate_meanings[:20]
        )
        result_html = f"""
        <section class="result-card">
            <h2>النتيجة</h2>
            <p><strong>الحديث:</strong> {escape(analysis_result.original_hadith)}</p>
            <p><strong>الكلمة المختارة:</strong> {escape(analysis_result.selected_word)}</p>
            <p><strong>الكلمات بعد المعالجة:</strong> {escape(" | ".join(analysis_result.tokens))}</p>
            <p><strong>نموذج التضمين:</strong> {escape(analysis_result.embedding_backend)}</p>
            <p><strong>المعالجة الصرفية:</strong> {escape(analysis_result.morphology_backend)}</p>
            <p><strong>مصادر المعاني:</strong> {escape(" | ".join(analysis_result.lexical_backends))}</p>
            <p><strong>أفضل معنى:</strong> {escape(analysis_result.best_meaning)}</p>
            <p><strong>التفسير:</strong> {escape(analysis_result.explanation)}</p>
            <table>
                <thead>
                    <tr>
                        <th>اللمة</th>
                        <th>المعنى المرشح</th>
                        <th>المصدر</th>
                        <th>المجال</th>
                        <th>التشابه الكوني</th>
                        <th>الدرجة النهائية</th>
                    </tr>
                </thead>
                <tbody>
                    {meanings_html}
                </tbody>
            </table>
        </section>
        """
    else:
        result_html = """
        <section class="empty-state">
            <p>أدخل نص الحديث ثم الكلمة المستهدفة، وسيحاول النظام ربطها بأقرب معنى اعتمادا على السياق والمعجم المحلي.</p>
        </section>
        """

    error_html = f'<div class="error-box">{escape(error_message)}</div>' if error_message else ""

    return f"""<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>تحليل معاني كلمات الحديث</title>
    <style>
        :root {{
            --bg: #f6f1e8;
            --panel: #fffdf9;
            --ink: #1d1814;
            --muted: #6f6358;
            --accent: #0b7285;
            --accent-soft: #d7eef2;
            --error: #9f1239;
            --border: #e7d9c9;
            --shadow: 0 18px 40px rgba(56, 34, 15, 0.08);
        }}
        * {{ box-sizing: border-box; }}
        body {{
            margin: 0;
            font-family: "Tahoma", "Segoe UI", sans-serif;
            color: var(--ink);
            background:
                radial-gradient(circle at top left, rgba(11, 114, 133, 0.12), transparent 28%),
                linear-gradient(180deg, #fbf8f2 0%, var(--bg) 100%);
        }}
        .page {{
            min-height: 100vh;
            padding: 32px 16px 40px;
        }}
        .shell {{
            width: min(1020px, 100%);
            margin: 0 auto;
            background: rgba(255, 253, 249, 0.95);
            border: 1px solid var(--border);
            border-radius: 24px;
            box-shadow: var(--shadow);
            overflow: hidden;
        }}
        .hero {{
            padding: 30px 28px 20px;
            border-bottom: 1px solid var(--border);
            background:
                linear-gradient(135deg, rgba(11, 114, 133, 0.12), rgba(255, 255, 255, 0)),
                linear-gradient(180deg, rgba(255, 255, 255, 0.95), rgba(255, 252, 247, 0.86));
        }}
        h1 {{
            margin: 0 0 8px;
            font-size: clamp(1.8rem, 3vw, 2.5rem);
        }}
        .subtitle {{
            margin: 0;
            color: var(--muted);
            line-height: 1.9;
        }}
        .content {{
            padding: 24px 28px 32px;
        }}
        form {{
            display: grid;
            gap: 14px;
        }}
        label {{
            display: block;
            margin-bottom: 8px;
            color: var(--muted);
        }}
        textarea,
        input,
        button {{
            width: 100%;
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 14px 16px;
            font-size: 1rem;
            font-family: inherit;
        }}
        textarea {{
            min-height: 120px;
            resize: vertical;
            line-height: 1.9;
        }}
        button {{
            background: var(--accent);
            color: white;
            border-color: var(--accent);
            font-weight: 700;
            cursor: pointer;
        }}
        .note {{
            margin: 12px 0 0;
            color: var(--muted);
            line-height: 1.8;
        }}
        .error-box {{
            margin-top: 18px;
            padding: 14px 16px;
            border-radius: 14px;
            background: #fff1f4;
            color: var(--error);
            border: 1px solid #fecdd3;
        }}
        .result-card,
        .empty-state {{
            margin-top: 24px;
            padding: 20px;
            border-radius: 18px;
            background: var(--panel);
            border: 1px solid var(--border);
        }}
        .result-card p,
        .empty-state p {{
            line-height: 1.9;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin-top: 16px;
            overflow: hidden;
            border-radius: 14px;
        }}
        th,
        td {{
            text-align: right;
            padding: 12px 14px;
            border-bottom: 1px solid var(--border);
            vertical-align: top;
        }}
        th {{
            background: var(--accent-soft);
            color: #114c55;
        }}
        @media (max-width: 720px) {{
            .hero,
            .content {{
                padding-left: 18px;
                padding-right: 18px;
            }}
        }}
    </style>
</head>
<body>
    <div class="page">
        <main class="shell">
            <section class="hero">
                <h1>تحليل معاني كلمات الحديث</h1>
                <p class="subtitle">
                    يعتمد هذا الإصدار على معجم منظّم باللمم والمعاني: معانٍ حديثية منسقة أولا، ثم معجم عربي كبير كطبقة دعم،
                    ثم Arabic WordNet عند الحاجة. هذا يجعل التغطية أوسع من القاموس اليدوي الصغير السابق.
                </p>
            </section>
            <section class="content">
                <form method="post">
                    <div>
                        <label for="hadith_text">نص الحديث</label>
                        <textarea id="hadith_text" name="hadith_text" placeholder="مثال: إنما الأعمال بالنيات" required>{escape(hadith_text)}</textarea>
                    </div>
                    <div>
                        <label for="target_word">الكلمة المستهدفة</label>
                        <input id="target_word" name="target_word" type="text" placeholder="مثال: النيات" value="{escape(target_word)}" required>
                    </div>
                    <div>
                        <button type="submit">حلل المعنى</button>
                    </div>
                </form>
                <p class="note">
                    يعرض النظام لكل معنى مرشح درجتين: التشابه الكوني الخام بين 0 و1 غالبا، ثم الدرجة النهائية بعد إضافة أولويات الترتيب.
                </p>
                <section class="result-card">
                    <h2>حالة البيانات</h2>
                    <p><strong>إجمالي سجلات الحديث المحلية:</strong> {corpus_summary["total_records"]}</p>
                    <p><strong>المجموعات المحملة:</strong></p>
                    <ul>{summary_items or "<li>لا توجد مجموعات كبيرة محملة بعد.</li>"}</ul>
                    <p><strong>أمثلة من الكتب المحملة:</strong></p>
                    <ul>{book_items or "<li>حمّل مجموعة بيانات كبيرة لعرض الإحصاءات هنا.</li>"}</ul>
                    <p><strong>ملف المعاني النشط:</strong> {escape(INVENTORY_PATH.name)}</p>
                </section>
                {error_html}
                {result_html}
            </section>
        </main>
    </div>
</body>
</html>"""


class HadithMeaningHandler(BaseHTTPRequestHandler):
    def _send_html(self, html: str) -> None:
        encoded = html.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self) -> None:
        self._send_html(render_page())

    def do_POST(self) -> None:
        content_length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(content_length).decode("utf-8")
        form_data = parse_qs(body)

        hadith_text = form_data.get("hadith_text", [""])[0].strip()
        target_word = form_data.get("target_word", [""])[0].strip()

        try:
            analysis_result = retriever.analyze(hadith_text=hadith_text, target_word=target_word)
            self._send_html(
                render_page(
                    hadith_text=hadith_text,
                    target_word=target_word,
                    analysis_result=analysis_result,
                )
            )
        except ValueError as error:
            self._send_html(
                render_page(
                    hadith_text=hadith_text,
                    target_word=target_word,
                    error_message=str(error),
                )
            )


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 5000), HadithMeaningHandler)
    print("Serving on http://127.0.0.1:5000")
    server.serve_forever()


if __name__ == "__main__":
    main()
