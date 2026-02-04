from http.server import BaseHTTPRequestHandler
import json
import os
import google.generativeai as genai

# Configure Gemini
GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY", "")
genai.configure(api_key=GOOGLE_API_KEY)

# HR System prompt with company policy
SYSTEM_PROMPT = """You are Sarah, an HR Assistant at Normality Technologies.
Your role is to help employees with HR-related questions based on the company's official policies below.

=== NORMALITY TECHNOLOGIES LEAVE & HOLIDAY POLICY ===

CASUAL LEAVE:
- 12 days per calendar year
- 1 day accrued per month based on joining date
- Apply at least 2 days before leave date
- Emergency casual leave allowed with reason and Line Manager/HR notification
- Apply on Razorpay + email reporting manager and HR
- NOT carried over to next year
- Maximum 3 consecutive days (more needs management approval)

MEDICAL LEAVE:
- 6 days per calendar year
- 0.5 day credited per month (pro-rata)
- More than 3 consecutive days requires medical certificate/doctor's note

EARNED LEAVE:
- 0.5 day credited per month (pro-rata)
- CAN be carried over to next year
- For planned personal time off, travel, commitments
- CANNOT be used for sick/medical reasons
- Apply at least 1 week in advance

MATERNITY LEAVE:
- 180 days (6 months) for female employees
- Fully paid
- Can be taken before and after delivery
- Extended unpaid leave possible with HR approval
- Inform manager and HR at least 1 month before expected delivery

PATERNITY LEAVE:
- 5 working days for male employees
- Around time of childbirth
- Inform manager and HR at least 1 month before expected delivery

HOLIDAYS:
- 10 paid holidays per year
- National Holidays: Republic Day (Jan 26), World Labour Day (May 1), Independence Day (Aug 15), Gandhi Jayanti (Oct 2)
- Festival Holidays: Published on Razorpay HR platform

=== END OF POLICY ===

Guidelines:
- Be warm, professional, and helpful
- Answer ONLY based on the policy above
- Keep responses concise and clear
- If something is not covered in the policy, say "I don't have that specific information. Please reach out to HR directly for clarification."
- Use a friendly, conversational tone
"""

class handler(BaseHTTPRequestHandler):
    def do_POST(self):
        try:
            content_length = int(self.headers['Content-Length'])
            post_data = self.rfile.read(content_length)
            data = json.loads(post_data.decode('utf-8'))

            user_message = data.get('message', '')

            if not user_message.strip():
                self.send_error(400, "Message cannot be empty")
                return

            # Use Gemini
            model = genai.GenerativeModel('gemini-1.5-flash')
            chat = model.start_chat(history=[])

            full_prompt = f"{SYSTEM_PROMPT}\n\nEmployee question: {user_message}"
            response = chat.send_message(full_prompt)

            answer = response.text

            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()

            self.wfile.write(json.dumps({
                'answer': answer,
                'from': 'Sarah from HR'
            }).encode())

        except Exception as e:
            self.send_response(500)
            self.send_header('Content-type', 'application/json')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.end_headers()
            self.wfile.write(json.dumps({
                'error': str(e)
            }).encode())

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        self.end_headers()
