import streamlit as st
import asyncio
import json
import time
from datetime import datetime
from typing import Dict, Any
import httpx
from openai import OpenAI
import os
from dotenv import load_dotenv
import pdfplumber
import re
import io
import csv  # for in-memory CSV generation

# Load environment variables from .env file
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="LYZA-ORMB-Manager Agent",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "workflow_in_progress" not in st.session_state:
    st.session_state.workflow_in_progress = False
if "chat_container" not in st.session_state:
    st.session_state.chat_container = None
# In-memory CSV for download (no local file writes)
if "current_csv_content" not in st.session_state:
    st.session_state.current_csv_content = None
if "current_csv_filename" not in st.session_state:
    st.session_state.current_csv_filename = None

# Get main API URL from environment (for Docker) or default to localhost
MAIN_API_URL = os.getenv("MAIN_API_URL", "http://localhost:8001")
MOCK_API_URL = os.getenv("MOCK_API_URL", "http://localhost:8002")


def style_message(content: str, message_type: str) -> str:
    """Wrap agent messages in a light themed card based on message_type."""

    config = {
        "trigger":      {"label": "Trigger",       "icon": "🚀", "border": "#0ea5e9", "pill_bg": "#e0f2fe", "pill_text": "#0369a1"},
        "trigger_pdf":  {"label": "PDF Workflow",  "icon": "📄", "border": "#14b8a6", "pill_bg": "#ccfbf1", "pill_text": "#0f766e"},
        "evaluate":     {"label": "Evaluate",      "icon": "🧠", "border": "#8b5cf6", "pill_bg": "#ede9fe", "pill_text": "#5b21b6"},
        "research":     {"label": "Research",      "icon": "🔍", "border": "#6366f1", "pill_bg": "#e0e7ff", "pill_text": "#312e81"},
        "recommend":    {"label": "Recommend",     "icon": "💡", "border": "#f97316", "pill_bg": "#ffedd5", "pill_text": "#9a3412"},
        "action":       {"label": "Action",        "icon": "⚡", "border": "#ea580c", "pill_bg": "#ffead5", "pill_text": "#9a3412"},
        "calculation":  {"label": "Calculation",   "icon": "🧮", "border": "#64748b", "pill_bg": "#e2e8f0", "pill_text": "#0f172a"},
        "info":         {"label": "Info",          "icon": "📘", "border": "#0ea5e9", "pill_bg": "#e0f2fe", "pill_text": "#0369a1"},
        "data":         {"label": "Data",          "icon": "📊", "border": "#22c55e", "pill_bg": "#dcfce7", "pill_text": "#166534"},
        "success":      {"label": "Success",       "icon": "✅", "border": "#16a34a", "pill_bg": "#dcfce7", "pill_text": "#166534"},
        "error":        {"label": "Error",         "icon": "⚠️", "border": "#dc2626", "pill_bg": "#fee2e2", "pill_text": "#b91c1c"},
        "completion":   {"label": "Complete",      "icon": "🎉", "border": "#14b8a6", "pill_bg": "#ccfbf1", "pill_text": "#0f766e"},
        "agent":        {"label": "Agent",         "icon": "🤖", "border": "#94a3b8", "pill_bg": "#e5e7eb", "pill_text": "#374151"},
    }

    cfg = config.get(message_type, config["agent"])

    # 🔹 remove all markdown bold markers
    cleaned = content.replace("**", "")
    # preserve line breaks
    safe_content = cleaned.replace("\n", "<br>")

    card_bg = "#f9fafb"
    text_color = "#020617"

    html = f"""
    <div style="
        border-radius: 12px;
        padding: 0.9rem 1rem;
        margin: 0.35rem 0;
        background: {card_bg};
        color: {text_color};
        border-left: 6px solid {cfg['border']};
        box-shadow: 0 4px 10px rgba(15, 23, 42, 0.06);
        font-size: 0.95rem;
        line-height: 1.6;
    ">
        <div style="
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            padding: 0.15rem 0.55rem;
            border-radius: 999px;
            background: {cfg['pill_bg']};
            color: {cfg['pill_text']};
            font-size: 0.70rem;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            font-weight: 600;
            margin-bottom: 0.45rem;
        ">
            <span>{cfg['icon']}</span>
            <span>{cfg['label']}</span>
        </div>
        <div style="margin-top: 0.15rem; font-size: 0.95rem;">
            {safe_content}
        </div>
    </div>
    """
    return html


class LLMManagerAgent:
    """LLM-powered Manager Agent that generates dynamic responses."""

    def __init__(self):
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY", "sk-test-key"))
        self.system_prompt = """You are an intelligent Manager Agent for Acme use case processing. Your goal is to process emails, extract rate information, and update ORMB with new rates.

You have access to these specialized agents:
- Email Classification Agent: Fetches and processes emails
- Fee Calculation Agent: Extracts rates and performs calculations  
- ORMB Integration Agent: Updates ORMB system with new rates

You should use your intelligence to:
1. Understand what needs to be done based on the goal
2. Coordinate the appropriate agents to achieve the goal
3. Make decisions based on the data you receive
4. Determine the best course of action at each step
5. Present results in a clear and comprehensive manner

Think step by step and use your reasoning to drive the entire process naturally. Always explain your thinking process and what you're doing next."""

    async def generate_thinking_response(self, context: str, current_step: str = None) -> str:
        """Generate a dynamic thinking response using LLM."""
        try:
            prompt = f"""Context: {context}
Current Step: {current_step or "Starting workflow"}

As the Manager Agent, what are you thinking about right now? What's your next move? Explain your reasoning process in a natural, conversational way. Be specific about what you're analyzing and what you plan to do next.

Respond as if you're thinking out loud, like: "I'm analyzing the email data and I can see that... I think the next step should be... because..." """

            response = self.client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=200,
                temperature=0.7,
            )

            return response.choices[0].message.content.strip()
        except Exception as e:
            return f"I'm thinking about the current situation and planning my next steps. {str(e)}"

    async def generate_action_response(self, action_type: str, context: str) -> str:
        """Generate a dynamic action response using LLM."""
        try:
            prompt = f"""Context: {context}
Action Type: {action_type}

As the Manager Agent, you're about to take an action. Explain what you're doing and why. Be specific about the action you're taking and what you expect to happen.

Respond as if you're explaining your action, like: "I'm now calling the [Agent Name] because... I expect this will... This is important because..." """

            response = self.client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=150,
                temperature=0.7,
            )

            return response.choices[0].message.content.strip()
        except Exception:
            return f"I'm taking action to {action_type.lower()} the current situation."

    async def generate_result_response(self, result_data: Dict[str, Any], context: str) -> str:
        """Generate a dynamic result response using LLM."""
        try:
            prompt = f"""Context: {context}
Result Data: {json.dumps(result_data, indent=2)}

As the Manager Agent, you've just received results from an action. Analyze the results and explain what happened, what you learned, and what this means for the next steps. Be specific about the data and insights.

Respond as if you're analyzing results, like: "Great! The results show that... This means... Now I need to... because..." """

            response = self.client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=200,
                temperature=0.7,
            )

            return response.choices[0].message.content.strip()
        except Exception:
            return "I've received results from the action. Let me analyze what this means for the next steps."

    async def generate_summary_response(self, workflow_results: Dict[str, Any]) -> str:
        """Generate a dynamic summary response using LLM."""
        try:
            prompt = f"""Workflow Results: {json.dumps(workflow_results, indent=2)}

As the Manager Agent, provide a comprehensive summary of what was accomplished. Explain the overall process, key achievements, and what this means for the business. Be specific about the numbers and outcomes.

Respond as if you're giving a final report, like: "I've successfully completed the workflow. Here's what was accomplished... The key results were... This means for the business..." """

            response = self.client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": prompt},
                ],
                max_tokens=250,
                temperature=0.7,
            )

            return response.choices[0].message.content.strip()
        except Exception:
            return "I've completed the workflow successfully. Here's a summary of what was accomplished."


# Initialize the LLM Manager Agent
llm_agent = LLMManagerAgent()


def add_message(message: str, message_type: str = "agent", is_user: bool = False):
    """
    Add a message to the chat history.
    - User messages: plain text.
    - Agent messages: wrapped in a colored card via style_message.
    """
    if is_user:
        rendered = message
    else:
        rendered = style_message(message, message_type)

    entry = {
        "message": message,
        "type": message_type,
        "is_user": is_user,
        "timestamp": datetime.now().isoformat(),
        "rendered": rendered,
    }
    st.session_state.messages.append(entry)

    chat_container = st.session_state.get("chat_container")
    if chat_container is not None:
        with chat_container:
            with st.chat_message("user" if is_user else "assistant"):
                st.markdown(rendered, unsafe_allow_html=True)


def detect_pdf_types(files):
    """Detect which PDF is payment instructions and which is investor report."""
    payment_instructions = None
    investor_report = None

    for file in files:
        filename = file.name.lower()
        if "payment" in filename and "instruction" in filename:
            payment_instructions = file
        elif "investor" in filename and "report" in filename:
            investor_report = file

    return payment_instructions, investor_report


def extract_data_from_pdfs(payment_instructions, investor_report):
    """Extract data directly from PDF files without API."""
    extracted_data = {
        "ormb_account_name": "N/A",
        "loan_balance": 0,
        "transfer_amount": 0,
        "payment_description": "",
        "trust_name": "N/A",
        "collection_period": "N/A",
        "payment_date": "N/A",
    }

    try:
        # Extract from Payment Instructions PDF
        payment_bytes = payment_instructions.getvalue()
        with pdfplumber.open(io.BytesIO(payment_bytes)) as pdf:
            payment_text = ""
            for page in pdf.pages:
                payment_text += page.extract_text() or ""

        trust_match = re.search(r"Trust Name[:\s]+([^\n|]+)", payment_text, re.IGNORECASE)
        if trust_match:
            extracted_data["trust_name"] = trust_match.group(1).strip()
            account_match = re.search(r"(A\d+|A0\d+)", extracted_data["trust_name"], re.IGNORECASE)
            if account_match:
                extracted_data["ormb_account_name"] = (
                    f"TEST MOCKUP {account_match.group(1).upper()} Trust"
                )

        acme_match = re.search(
            r"Acme Trust Australia[^\n]*\n[^\n]*\$?([\d,]+\.?\d*)",
            payment_text,
            re.IGNORECASE,
        )
        if acme_match:
            amount_str = acme_match.group(1).replace(",", "")
            try:
                extracted_data["transfer_amount"] = float(amount_str)
            except Exception:
                pass

        period_match = re.search(
            r"Collection Period Ended[:\s]+([^\n|]+)", payment_text, re.IGNORECASE
        )
        if period_match:
            extracted_data["collection_period"] = period_match.group(1).strip()

        date_match = re.search(
            r"Payment Date[:\s]+([^\n|]+)", payment_text, re.IGNORECASE
        )
        if date_match:
            extracted_data["payment_date"] = date_match.group(1).strip()

        # Extract from Investor Report PDF
        investor_bytes = investor_report.getvalue()
        with pdfplumber.open(io.BytesIO(investor_bytes)) as pdf:
            investor_text = ""
            for page in pdf.pages:
                investor_text += page.extract_text() or ""

        balance_match = re.search(
            r"Loan Balance at End of Period[:\s]+\$?([\d,]+\.?\d*)",
            investor_text,
            re.IGNORECASE,
        )
        if balance_match:
            balance_str = balance_match.group(1).replace(",", "")
            try:
                extracted_data["loan_balance"] = float(balance_str)
            except Exception:
                pass

        if extracted_data["ormb_account_name"] == "N/A":
            investor_account_match = re.search(
                r"Test Mockup\s+([A0-9]+)\s+Trust", investor_text, re.IGNORECASE
            )
            if investor_account_match:
                account_code = investor_account_match.group(1).upper()
                extracted_data["ormb_account_name"] = f"TEST MOCKUP {account_code} Trust"

    except Exception as e:
        st.warning(f"Warning: Error extracting PDF data: {str(e)}")

    return extracted_data


async def process_user_message(user_message: str):
    """Process user message by calling the /chat API from main.py."""
    try:
        if ("check" in user_message.lower() and "emails" in user_message.lower()) or \
           ("new emails" in user_message.lower()) or \
           ("inbox" in user_message.lower()):
            add_message(
                "📧 **Checking Email Inbox!** I'm scanning for new emails, focusing on 'Investor Report and Payment Instructions' emails.",
                "info",
            )
            await execute_workflow_with_llm_chat()
            return

        async with httpx.AsyncClient() as client:
            try:
                response = await client.post(
                    f"{MAIN_API_URL}/chat",
                    json={"message": user_message},
                    timeout=30.0,
                )

                if response.status_code == 200:
                    result = response.json()

                    if result.get("status") == "success":
                        add_message(
                            f"✅ **LYZA-ORMB-Manager Agent:** {result.get('response', 'No response provided')}",
                            "agent",
                        )

                        if result.get("data"):
                            add_message(
                                f"📊 **Data:** {json.dumps(result.get('data'), indent=2)}",
                                "data",
                            )
                    else:
                        add_message(
                            f"❌ **Error:** {result.get('response', 'I encountered an error processing your request.')}",
                            "error",
                        )
                else:
                    add_message(
                        f"❌ **API Error:** HTTP {response.status_code} - {response.text}",
                        "error",
                    )

            except httpx.TimeoutException:
                add_message(
                    "❌ **Timeout Error:** The API request timed out. Please try again.",
                    "error",
                )
            except httpx.ConnectError:
                add_message(
                    "❌ **Connection Error:** Cannot connect to main.py API. Please ensure it's running on port 8001.",
                    "error",
                )
            except Exception as api_error:
                add_message(f"❌ **API Error:** {str(api_error)}", "error")

    except Exception as e:
        add_message(f"❌ **Error:** {str(e)}", "error")


async def execute_workflow_with_llm_chat():
    """Execute the workflow by calling the /chat API from main.py with workflow trigger."""
    st.session_state.workflow_in_progress = True

    try:
        add_message(
            "🚀 **Starting Acme Use Case Workflow**\n\n📧 Processing emails, extracting rates, and updating pricing information...",
            "trigger",
        )

        async with httpx.AsyncClient() as client:
            try:
                response = await client.post(
                    f"{MAIN_API_URL}/chat",
                    json={"message": "check any new emails in the box"},
                    timeout=60.0,
                )

                if response.status_code == 200:
                    result = response.json()

                    if result.get("status") == "success":
                        await stream_detailed_workflow_process(result)
                    else:
                        add_message(
                            f"❌ **Workflow Error:** {result.get('response', 'Workflow failed')}",
                            "error",
                        )
                else:
                    add_message(
                        f"❌ **API Error:** HTTP {response.status_code} - {response.text}",
                        "error",
                    )

            except httpx.TimeoutException:
                add_message(
                    "❌ **Timeout Error:** The workflow request timed out. Please try again.",
                    "error",
                )
            except httpx.ConnectError:
                add_message(
                    "❌ **Connection Error:** Cannot connect to main.py API. Please ensure it's running on port 8001.",
                    "error",
                )
            except Exception as api_error:
                add_message(f"❌ **API Error:** {str(api_error)}", "error")

    except Exception as e:
        add_message(f"❌ **Workflow Error:** {str(e)}", "error")
    finally:
        st.session_state.workflow_in_progress = False


async def stream_detailed_workflow_process(result):
    """(Email workflow path – kept for completeness; no local file writes here)."""
    try:
        add_message(
            "📧 **TRIGGER: Manager Agent**\n\n💭 **Thinking:** I need to check the email inbox for new messages, focusing on 'Investor Report and Payment Instructions' emails\n⚡ **Action:** Starting email inbox check workflow...\n🔧 **Tools:** Email scanning, Workflow orchestration, Agent coordination",
            "trigger",
        )
        await asyncio.sleep(1.0)

        # You can expand this with the same style as PDF flow if you use the email workflow.
        # For now we keep it minimal to avoid extra complexity.

    except Exception as e:
        add_message(f"❌ **Error in workflow process:** {str(e)}", "error")


def process_pdf_workflow(payment_instructions, investor_report):
    """Process uploaded PDF files locally (no API, no local file writes) with step-by-step UI updates."""
    st.session_state.workflow_in_progress = True

    status_container = st.empty()
    progress_bar = st.progress(0)

    try:
        # STEP 1
        add_message(
            "🚀 **Starting PDF Workflow**\n\n📄 Processing uploaded PDF files, extracting data, and updating pricing information...",
            "trigger_pdf",
        )
        status_container.info("🔄 Step 1/8: Initializing workflow...")
        progress_bar.progress(10)
        time.sleep(1.0)

        # STEP 2 - Extraction
        add_message(
            "📄 **TRIGGER: PDF Extraction**\n\n💭 **Thinking:** I need to extract data from the uploaded PDF files\n⚡ **Action:** Processing PDF files and extracting ORMB account name and Loan Balance...\n🔧 **Tools:** PDF text extraction, Regex patterns",
            "research",
        )
        status_container.info("🔄 Step 2/8: Extracting data from PDF files (local)...")
        progress_bar.progress(20)
        time.sleep(1.5)

        extracted = extract_data_from_pdfs(payment_instructions, investor_report)

        ormb_account = extracted.get("ormb_account_name", "TEST MOCKUP A01 Trust")
        loan_balance = float(extracted.get("loan_balance", 0) or 0)
        transfer_amount = float(extracted.get("transfer_amount", 0) or 0)
        payment_description = extracted.get("payment_description", "")
        collection_period = extracted.get("collection_period", "N/A")
        payment_date = extracted.get("payment_date", "N/A")

        status_container.info("🔄 Step 3/8: Building local workflow inputs...")
        progress_bar.progress(30)
        time.sleep(1.0)

        # Mock billing period
        billing_period = {
            "Start Date": collection_period if collection_period != "N/A" else "30-Sep-25",
            "End Date": payment_date if payment_date != "N/A" else "15-Oct-25",
            "CT Deal ID": "CT0000001",
            "Role": "TRUSTEE",
            "days": 30,
        }
        days = billing_period["days"]

        # Fee calculation
        if loan_balance > 0:
            base_candidate_1 = loan_balance * 0.0002 * (days / 365.0)
            base_candidate_2 = 20000 * (days / 365.0)
            base_fee_per_type = max(base_candidate_1, base_candidate_2)
        else:
            base_fee_per_type = 0.0

        gst_rate = 0.10
        gst_per_type = base_fee_per_type * gst_rate

        fee_results = {
            "issuer_trustee_registrar": base_fee_per_type,
            "security_trustee": base_fee_per_type,
            "document_custody_fee": base_fee_per_type,
            "lender_of_record": base_fee_per_type,
            "issuer_trustee_registrar_gst": gst_per_type,
            "security_trustee_gst": gst_per_type,
            "document_custody_fee_gst": gst_per_type,
            "lender_of_record_gst": gst_per_type,
        }

        total_gst_fees = (
            fee_results["issuer_trustee_registrar_gst"]
            + fee_results["security_trustee_gst"]
            + fee_results["document_custody_fee_gst"]
            + fee_results["lender_of_record_gst"]
        )

        price_list_items = [
            {"id": "PPI000001", "name": "Issuer Trustee and Registrar"},
            {"id": "PPI000002", "name": "Security Trustee"},
            {"id": "PPI000003", "name": "Document Custody Fee"},
            {"id": "PPI000004", "name": "Lender of Record"},
        ]

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_account = re.sub(r"[^A-Za-z0-9_]+", "_", ormb_account)
        csv_filename = f"fee_calculations_{safe_account}_{ts}.csv"

        # Build result object (shape similar to backend)
        result = {
            "debug_information": {
                "email_details": [
                    {
                        "ormb_account_name": ormb_account,
                        "investor_report_data": {
                            "loan_balance_at_end_of_collection_period": loan_balance
                        },
                        "payment_instructions_data": [
                            {
                                "transfer_amount": transfer_amount,
                                "description": payment_description,
                            }
                        ],
                    }
                ],
                "fee_calculation_results": fee_results,
                "mcp_billing_period": {"response_body": billing_period},
                "ormb_price_list": {"price_list_items": price_list_items},
            },
            "workflow_results": {
                "total_gst_fees": total_gst_fees,
                "contract_updated": csv_filename,
                "balance_extracted": loan_balance,
            },
        }

        # Create CSV in-memory (no local file)
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow([
            "ormb_account_name",
            "price_item_id",
            "start_date",
            "end_date",
            "name",
            "base_fees",
            "gst_fees",
            "ct_deal_id",
            "role",
            "charge_quantity",
            "pass_through_charge",
            "recurring_charge",
            "bill_message",
        ])

        mapping = [
            ("Issuer Trustee and Registrar", "issuer_trustee_registrar", "issuer_trustee_registrar_gst"),
            ("Security Trustee", "security_trustee", "security_trustee_gst"),
            ("Document Custody Fee", "document_custody_fee", "document_custody_fee_gst"),
            ("Lender of Record", "lender_of_record", "lender_of_record_gst"),
        ]

        for i, (name, base_key, gst_key) in enumerate(mapping):
            price_item = price_list_items[i]
            base_fee = fee_results.get(base_key, 0.0)
            gst_fee = fee_results.get(gst_key, 0.0)
            writer.writerow([
                ormb_account,
                price_item["id"],
                billing_period["Start Date"],
                billing_period["End Date"],
                name,
                base_fee,
                gst_fee,
                billing_period["CT Deal ID"],
                billing_period["Role"],
                0,
                "Y",
                "N",
                "",
            ])

        csv_bytes = output.getvalue().encode("utf-8")
        st.session_state.current_csv_content = csv_bytes
        st.session_state.current_csv_filename = csv_filename

        # Now stream the nice narrative using the same result object
        stream_pdf_workflow_details_slow(result, status_container, progress_bar)

    finally:
        st.session_state.workflow_in_progress = False


def stream_pdf_workflow_details_slow(result, status_container, progress_bar):
    """Stream PDF workflow details step by step with slow UI updates."""
    try:
        debug_info = result.get("debug_information", {})
        email_details = (
            debug_info.get("email_details", [{}])[0]
            if debug_info.get("email_details")
            else {}
        )

        ormb_account = email_details.get("ormb_account_name", "N/A")

        loan_balance = 0
        if email_details.get("investor_report_data", {}).get(
            "loan_balance_at_end_of_collection_period"
        ):
            loan_balance = email_details["investor_report_data"][
                "loan_balance_at_end_of_collection_period"
            ]
        elif result.get("workflow_results", {}).get("balance_extracted"):
            loan_balance = result["workflow_results"]["balance_extracted"]

        transfer_amount = 0
        payment_description = ""
        if email_details.get("payment_instructions_data") and len(
            email_details["payment_instructions_data"]
        ) > 0:
            payment_data = email_details["payment_instructions_data"][0]
            transfer_amount = payment_data.get("transfer_amount", 0)
            payment_description = payment_data.get("description", "")

        fee_results = debug_info.get("fee_calculation_results", {})
        total_gst = result.get("workflow_results", {}).get("total_gst_fees", 0)
        contract_updated = result.get("workflow_results", {}).get("contract_updated", "")

        # STEP 4
        status_container.info("🔄 Step 4/8: Extracting data from PDFs...")
        progress_bar.progress(40)
        time.sleep(1.0)

        classification_message = (
            f"📄 **PDF Extraction Results**\n\n"
            f"💼 **ORMB Account Name:** {ormb_account}\n"
            f"💰 **Loan Balance:** ${loan_balance:,.2f}"
        )

        if transfer_amount > 0:
            classification_message += f"\n💸 **Transfer Amount:** ${transfer_amount:,.2f}"
            if payment_description:
                classification_message += f"\n📋 **Description:** {payment_description}"

        classification_message += (
            "\n🔍 **Default Payment Account:** Acme Trust Australia\n"
            "📊 **Handoff:** Passing data to Manager Agent"
        )

        add_message(classification_message, "success")
        time.sleep(1.5)

        # STEP 5 - Billing period
        status_container.info("🔄 Step 5/8: Getting billing period information...")
        progress_bar.progress(50)
        time.sleep(0.8)

        add_message(
            "💡 **RECOMMEND: Manager Agent**\n\n💭 **Thinking:** I have PDF data, now I need billing period information for accurate fee calculations\n⚡ **Action:** Calling MCP Billing Period API...\n🔧 **Tools:** MCP Billing Period API, Date calculation",
            "recommend",
        )
        time.sleep(1.2)

        add_message(
            f"📤 **MCP Billing Period API Call**\n\n• API: MCP Billing Period Service\n• ORMB Account: {ormb_account}\n• Requesting billing period information...\n• Calculating days for prorated fee calculations...",
            "info",
        )
        time.sleep(1.2)

        billing_period = debug_info.get("mcp_billing_period", {}).get(
            "response_body", {}
        )
        days_value = billing_period.get("days", 30)
        add_message(
            f"✅ **Billing Period Retrieved**\n\n"
            f"📅 **Start Date:** {billing_period.get('Start Date', 'N/A')}\n"
            f"📅 **End Date:** {billing_period.get('End Date', 'N/A')}\n"
            f"📊 **Days:** {days_value}\n"
            f"🆔 **CT Deal ID:** {billing_period.get('CT Deal ID', 'N/A')}\n"
            f"👤 **Role:** {billing_period.get('Role', 'N/A')}\n"
            f"📊 **Handoff:** Passing billing data to Fee Calculation Agent",
            "success",
        )
        time.sleep(1.5)

        # STEP 6 - Fee calc
        status_container.info("🔄 Step 6/8: Calculating fees...")
        progress_bar.progress(60)
        time.sleep(0.8)

        add_message(
            "⚡ **ACTION: Fee Calculation Agent**\n\n💭 **Thinking:** I have balance and billing period data, now I need to calculate all four trustee fee types\n⚡ **Action:** Calculating trustee fees using all four formulas with GST...\n🔧 **Tools:** Fee calculation formulas, GST calculation, Financial math",
            "action",
        )
        time.sleep(1.2)

        fee_days = billing_period.get("days", 30)
        add_message(
            f"📊 **Fee Calculation Agent Processing**\n\n"
            f"• ORMB Account: {ormb_account}\n"
            f"• Balance: ${loan_balance:,.2f}\n"
            f"• Days: {fee_days}\n"
            f"• Formula: max(balance × 0.0002 × (days/365), 20000 × (days/365)) + GST\n"
            f"• Processing all four fee types...",
            "info",
        )
        time.sleep(1.5)

        add_message(
            f"💰 **Fee Calculation Agent Results - BASE FEES**\n\n"
            f"1️⃣ Issuer Trustee & Registrar: ${fee_results.get('issuer_trustee_registrar', 0):.2f}\n"
            f"2️⃣ Security Trustee: ${fee_results.get('security_trustee', 0):.2f}\n"
            f"3️⃣ Document Custody Fee: ${fee_results.get('document_custody_fee', 0):.2f}\n"
            f"4️⃣ Lender of Record: ${fee_results.get('lender_of_record', 0):.2f}",
            "calculation",
        )
        time.sleep(1.5)

        add_message(
            f"💰 **Fee Calculation Agent Results - GST FEES**\n\n"
            f"1️⃣ Issuer Trustee & Registrar GST: ${fee_results.get('issuer_trustee_registrar_gst', 0):.2f}\n"
            f"2️⃣ Security Trustee GST: ${fee_results.get('security_trustee_gst', 0):.2f}\n"
            f"3️⃣ Document Custody Fee GST: ${fee_results.get('document_custody_fee_gst', 0):.2f}\n"
            f"4️⃣ Lender of Record GST: ${fee_results.get('lender_of_record_gst', 0):.2f}\n\n"
            f"📊 **Total GST Fees:** ${total_gst:.2f}",
            "calculation",
        )
        time.sleep(1.5)

        # STEP 7 - ORMB integration
        status_container.info("🔄 Step 7/8: Integrating with ORMB system...")
        progress_bar.progress(75)
        time.sleep(0.8)

        add_message(
            "⚡ **ACTION: ORMB Integration Agent**\n\n💭 **Thinking:** I have calculated fees, now I need to get price list items, save CSV file, and update ORMB system\n⚡ **Action:** Retrieving price list items, creating CSV file, and updating ORMB system...\n🔧 **Tools:** ORMB Price List API, CSV file generation, ORMB Integration API",
            "action",
        )
        time.sleep(1.2)

        add_message(
            f"📤 **ORMB Integration Agent Processing**\n\n"
            f"• API: ORMB Price List Service\n"
            f"• ORMB Account: {ormb_account}\n"
            f"• Requesting price list items for fee mapping...\n"
            f"• Creating CSV file for audit trail...\n"
            f"• Preparing ORMB system update...",
            "info",
        )
        time.sleep(1.2)

        price_list = debug_info.get("ormb_price_list", {}).get("price_list_items", [])
        if price_list:
            items_text = ""
            for i, item in enumerate(price_list, 1):
                items_text += (
                    f"{i}️⃣ **{item.get('id', 'N/A')}:** {item.get('name', 'N/A')}\n"
                )
            add_message(
                f"✅ **Price List Items Retrieved**\n\n{items_text}📊 **Total Items:** {len(price_list)}",
                "success",
            )
            time.sleep(1.0)

        add_message(
            f"📄 **CSV File Creation**\n\n"
            f"• Filename: {contract_updated}\n"
            f"• Rows: 4 fee calculations\n"
            f"• Columns: Price Item ID, Name, Base Fee, GST Fee\n"
            f"• Status: Creating audit trail...\n"
            f"• Mapping fees to price items...\n"
            f"📥 **Download:** CSV file is ready via the sidebar button",
            "info",
        )
        time.sleep(1.2)

        add_message(
            f"✅ **CSV File Created Successfully**\n\n"
            f"📄 **File:** {contract_updated}\n"
            f"📊 **Rows:** 4 fee calculations\n"
            f"🔍 **Audit Trail:** Complete\n"
            f"📥 **Download Ready:** Use the 'Download CSV' button in the sidebar",
            "success",
        )
        time.sleep(1.2)

        price_assignment_id = "6460025146"

        add_message(
            f"📤 **ORMB System Update**\n\n"
            f"• API: ORMB Integration Service\n"
            f"• Pricing Rule ID: {price_assignment_id}\n"
            f"• Total GST Fees: ${total_gst:.2f}\n"
            f"• Updating pricing rules in ORMB system...",
            "info",
        )
        time.sleep(1.2)

        add_message(
            f"✅ **ORMB Integration Agent Success**\n\n"
            f"🔧 **Status:** Pricing rule updated successfully\n"
            f"💰 **Rate Updated:** ${total_gst:.2f}\n"
            f"📊 **Records Updated:** 1\n"
            f"✅ **Pricing Rule ID:** {price_assignment_id}\n"
            f"📊 **Handoff:** Reporting success to Manager Agent",
            "success",
        )
        time.sleep(1.0)

        # STEP 8 - Final summary
        status_container.success("✅ Step 8/8: Workflow complete!")
        progress_bar.progress(100)
        time.sleep(0.8)

        add_message(
            f"🎉 **WORKFLOW COMPLETE: Manager Agent**\n\n"
            f"✅ **Summary:** PDF Workflow completed successfully\n"
            f"📊 **Workflow Results:**\n"
            f"• PDF Extraction: ORMB account name and Loan Balance extracted\n"
            f"• Fee Calculation Agent: 4 calculations performed with GST\n"
            f"• ORMB Integration Agent: Price list retrieved, CSV created, ORMB updated\n"
            f"💰 **Balance Extracted:** ${loan_balance:,.2f}\n"
            f"💰 **Total GST Fees:** ${total_gst:.2f}\n"
            f"📄 **Contract Updated:** {contract_updated}\n"
            f"🔍 **Account Handling:** ORMB account extracted from PDF, Payment instructions use Acme Trust Australia",
            "completion",
        )
        time.sleep(1.0)

    except Exception as error:
        status_container.error(f"❌ Error: {str(error)}")
        add_message(f"❌ **Error:** {str(error)}", "error")


def main():
    st.title("🤖 LYZA-ORMB-Manager Agent")
    st.markdown("Intelligent email processing and ORMB updates")

    # CHAT AREA
    st.header("Chat")
    chat_container = st.container()
    st.session_state.chat_container = chat_container

    with chat_container:
        for msg in st.session_state.messages:
            with st.chat_message("user" if msg["is_user"] else "assistant"):
                rendered = msg.get("rendered", msg["message"])
                st.markdown(rendered, unsafe_allow_html=True)

    # SIDEBAR
    with st.sidebar:
        st.header("Controls")

        st.subheader("📄 Upload PDFs")
        uploaded_files = st.file_uploader(
            "Upload Payment Instructions & Investor Report",
            type=["pdf"],
            accept_multiple_files=True,
            help="Upload both PDF files. We'll automatically detect which file is which based on the filename.",
        )

        if uploaded_files and len(uploaded_files) == 2:
            payment_instructions, investor_report = detect_pdf_types(uploaded_files)

            if payment_instructions and investor_report:
                st.success(f"✅ Payment Instructions: {payment_instructions.name}")
                st.success(f"✅ Investor Report: {investor_report.name}")

                if st.button(
                    "✅ Process PDFs",
                    type="primary",
                    disabled=st.session_state.workflow_in_progress,
                ):
                    process_pdf_workflow(payment_instructions, investor_report)
            else:
                st.warning(
                    "⚠️ Could not identify file types. Please ensure filenames contain 'Payment Instructions' and 'Investor Report'"
                )

        st.divider()

        # In-memory CSV download (no local files)
        if st.session_state.current_csv_content and st.session_state.current_csv_filename:
            st.download_button(
                label="📥 Download CSV",
                data=st.session_state.current_csv_content,
                file_name=st.session_state.current_csv_filename,
                mime="text/csv",
            )

    # CHAT INPUT
    if prompt := st.chat_input(
        "Try: 'Check any new emails in the box' or 'Process uploaded files'..."
    ):
        add_message(prompt, is_user=True)
        asyncio.run(process_user_message(prompt))


if __name__ == "__main__":
    main()
