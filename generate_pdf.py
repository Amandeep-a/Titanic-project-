from fpdf import FPDF

class PDF(FPDF):
    def header(self):
        self.set_font("helvetica", "B", 15)
        self.cell(0, 10, "Titanic ML Project - Q&A Guide", border=False, new_x="LMARGIN", new_y="NEXT", align="C")
        self.ln(10)

    def footer(self):
        self.set_y(-15)
        self.set_font("helvetica", "I", 8)
        self.cell(0, 10, f"Page {self.page_no()}", align="C")

def generate_qa_pdf(filename="Titanic_ML_Explanation_QA.pdf"):
    pdf = PDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)
    
    qa_pairs = [
        {
            "q": "1. What does the 'Input Profile' represent?",
            "a": "The 'Input Profile' displays the exact passenger details that were fed into the Machine Learning model. This includes attributes like their Ticket Class, Sex, Age, Fare paid, and Family Size. The model uses these specific details to calculate the probability of survival."
        },
        {
            "q": "2. What is the purpose of the 'AI Decision Explanation'?",
            "a": "The 'AI Decision Explanation' provides a human-readable summary of why the AI made a certain prediction. Instead of just giving a 'Survived' or 'Not Survived' result, it highlights the most significant factors (e.g., being in First-class, or being female) that heavily influenced the model's final decision."
        },
        {
            "q": "3. What is a 'SHAP Waterfall Plot' and how does it work?",
            "a": "A SHAP (SHapley Additive exPlanations) Waterfall Plot is an advanced visualization used in Explainable AI. It breaks down the model's prediction to show exactly how much each feature contributed to the final result. Features that push the prediction towards 'Survived' are typically shown in red/positive, while those pushing towards 'Not Survived' are shown in blue/negative. It starts from a baseline average and adds/subtracts the impact of each feature to reach the final prediction."
        },
        {
            "q": "4. How did 'Class: 1' and 'Sex: female' likely impact this specific prediction?",
            "a": "Historically, the 'women and children first' protocol and the physical location of first-class cabins meant that first-class female passengers had the highest survival rates on the Titanic. The model learned this historical pattern, so having 'Class: 1' and 'Sex: female' strongly pushes the AI prediction towards 'Survived'."
        },
        {
            "q": "5. Why are Explainable AI (XAI) features like SHAP important in this project?",
            "a": "Machine Learning models can often act as 'black boxes' where the reasoning behind a decision is hidden. By integrating SHAP, the project becomes an Enterprise-grade system because it builds trust and transparency. Users can verify that the model is making decisions based on logical, historically accurate patterns rather than random noise."
        }
    ]

    for item in qa_pairs:
        pdf.set_font("helvetica", "B", 12)
        pdf.multi_cell(w=190, h=8, txt=item["q"])
        pdf.set_font("helvetica", "", 11)
        pdf.multi_cell(w=190, h=6, txt=item["a"])
        pdf.ln(8)

    pdf.output(filename)
    print(f"PDF generated successfully at {filename}")

if __name__ == "__main__":
    generate_qa_pdf()
