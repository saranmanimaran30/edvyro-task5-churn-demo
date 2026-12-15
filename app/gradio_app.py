"""Same demo with Gradio (works on Hugging Face Spaces).   python gradio_app.py"""
import joblib
import gradio as gr
import pandas as pd

pipeline = joblib.load('churn_pipeline.joblib')


def predict(region, plan, tenure_months, days_since_last_login):
    # TODO: validate inputs, build a one-row DataFrame with ALL columns, return risk and reasons
    return 'TODO'


demo = gr.Interface(fn=predict,
                    inputs=[gr.Dropdown(['East', 'North', 'South', 'West'], label='Region'), gr.Textbox(label='Plan'),
                            gr.Number(label='Tenure (months)'), gr.Number(label='Days since last login')],
                    outputs=gr.Textbox(label='Churn risk'),
                    title='PageLeaf churn risk (demo)', description='Practice model on fictional data.')
demo.launch()
