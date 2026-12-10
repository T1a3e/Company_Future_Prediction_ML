import random
import uuid
from pathlib import Path

import duckdb
import gradio as gr
import pandas as pd

DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "part3_recursive_test_predictions.feather"
SIRENE_PATH = DATA_PATH.parent / "stock-stockunitelegale-parquet.parquet"

predictions = pd.read_feather(DATA_PATH)

# Company names from the SIRENE register, only for the companies in the predictions file
wanted = pd.DataFrame({"siren": predictions["siren"].unique()})
names = duckdb.sql(f"""
    SELECT w.siren, f.denominationUniteLegale AS name
    FROM wanted w
    LEFT JOIN '{SIRENE_PATH.as_posix()}' f ON f.siren = w.siren
""").df()
names["name"] = names["name"].fillna("(name unknown)")

# Dropdown entries: (text shown, value used)
company_choices = sorted(
    ((f"{row.name} ({row.siren})", row.siren) for row in names.itertuples()),
    key=lambda item: item[0],
)


def effect_html(closed):
    """Falling money if the company is still open, error pop-ups if it closed."""
    t = uuid.uuid4().hex[:8]  # unique per click so the animation restarts
    if closed:
        css = f"""
        .err-{t}{{position:fixed;width:210px;background:#fff;border:2px solid #c00;border-radius:6px;
             box-shadow:0 4px 14px rgba(0,0,0,.35);opacity:0;pointer-events:none;z-index:9999;
             font-family:sans-serif;font-size:14px;color:#222;padding-bottom:10px;
             animation:pop-{t} 4.5s forwards}}
        .err-title-{t}{{background:#c00;color:#fff;padding:4px 8px;margin-bottom:8px;font-weight:bold}}
        .err-body-{t}{{padding:0 10px}}
        @keyframes pop-{t}{{0%{{opacity:0;transform:scale(.6)}}10%{{opacity:1;transform:scale(1)}}
                       80%{{opacity:1}}100%{{opacity:0}}}}
        """
        items = "".join(
            f'<div class="err-{t}" style="left:{random.randint(3, 75)}%;top:{random.randint(8, 70)}%;'
            f'animation-delay:{i * 0.35:.2f}s"><div class="err-title-{t}">Error</div>'
            f'<div class="err-body-{t}">Company closed.</div></div>'
            for i in range(9)
        )
    else:
        css = f"""
        .coin-{t}{{position:fixed;top:-70px;pointer-events:none;z-index:9999;
              animation:fall-{t} 3.5s linear forwards}}
        @keyframes fall-{t}{{to{{transform:translateY(115vh) rotate(360deg)}}}}
        """
        items = "".join(
            f'<div class="coin-{t}" style="left:{random.randint(0, 95)}%;'
            f'animation-delay:{random.random() * 2:.2f}s;font-size:{random.randint(26, 46)}px">'
            f'{random.choice(["💰", "💵", "🪙"])}</div>'
            for _ in range(40)
        )
    return f"<style>{css}</style>{items}"


def lookup(siren, date):
    if not siren or not date:
        return "Pick a company and a date.", ""
    row = predictions[
        (predictions["siren"] == siren)
        & (predictions["landmark_date"].dt.strftime("%Y-%m-%d") == date)
    ]
    if row.empty:
        return "No data for this company and date.", ""
    row = row.iloc[0]
    closed = row["failed_24m"] == 1
    actual = "closed within 24 months" if closed else "still open after 24 months"
    average = predictions["failed_24m"].mean()
    text = (
        f"Predicted risk (direct): {row['direct']:.1%}\n"
        f"Predicted risk (recursive): {row['recursive']:.1%}\n"
        f"Average closure rate in the data: {average:.1%}\n"
        f"What happened: {actual}"
    )
    return text, effect_html(closed)


def dates_for(siren):
    dates = predictions.loc[predictions["siren"] == siren, "landmark_date"]
    choices = sorted(dates.dt.strftime("%Y-%m-%d").unique())
    return gr.Dropdown(choices=choices, value=choices[0] if choices else None)


def clear_visual():
    return ""


with gr.Blocks(title="Company closure risk") as demo:
    gr.Markdown("# Company closure risk\nPick a company to compare the predicted risk with what happened.")
    siren_box = gr.Dropdown(
        choices=company_choices,
        label="Company (type to search)",
        filterable=True,
    )
    date_box = gr.Dropdown(choices=[], label="Date")
    button = gr.Button("Show prediction")
    result = gr.Textbox(label="Result", lines=5)
    visual = gr.HTML()

    siren_box.change(dates_for, inputs=siren_box, outputs=date_box)
    button.click(clear_visual, outputs=visual).then(
        lookup, inputs=[siren_box, date_box], outputs=[result, visual]
    )

if __name__ == "__main__":
    demo.launch()