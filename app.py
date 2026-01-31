import gradio as gr
import pandas as pd
import pickle
import numpy as np

#Load model
with open("Loan_Approval_Prediction_System.pkl", "rb") as f:
    model = pickle.load(f)

#Predict
def predict_loan(
    gender, married, dependents, education, self_employed,
    applicant_income, coapplicant_income, loan_amount,
    loan_term, credit_history, property_area
):
    input_df = pd.DataFrame([[
        gender, married, dependents, education, self_employed,
        applicant_income, coapplicant_income, loan_amount,
        loan_term, credit_history, property_area
    ]],
    columns=[
        "Gender", "Married", "Dependents", "Education", "Self_Employed",
        "ApplicantIncome", "CoapplicantIncome", "LoanAmount",
        "Loan_Amount_Term", "Credit_History", "Property_Area"
    ])

    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)

    status = "You get It" if prediction == 1 else "Sorry"

    return f"{status}\nApproval Probability: {probability[0][1]:.2f}%"

#UI
inputs = [
    gr.Radio(["Male", "Female"], label="Gender"),
    gr.Radio(["Yes", "No"], label="Married"),
    gr.Dropdown(["0", "1", "2", "3+"], label="Dependents"),
    gr.Radio(["Graduate", "Not Graduate"], label="Education"),
    gr.Radio(["Yes", "No"], label="Self Employed"),
    gr.Number(label="Applicant Income"),
    gr.Number(label="Co-applicant Income"),
    gr.Number(label="Loan Amount (in thousands)"),
    gr.Number(label="Loan Term (months)", value=360),
    gr.Radio([1.0, 0.0], label="Credit History (1 = Good)"),
    gr.Radio(["Urban", "Semiurban", "Rural"], label="Property Area")
]

app = gr.Interface(
    fn=predict_loan,
    inputs=inputs,
    outputs="text",
    title="Loan Approval Prediction"
)

app.launch(share=True)