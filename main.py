from openai import OpenAI
import dotenv
import os
import sys

dotenv.load_dotenv()
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
MODEL_NAME = os.getenv("MODEL_NAME")
client = None


if not OPENROUTER_API_KEY:
    print("⚠️ Warning: OPENROUTER_API_KEY not found in environment!")
else:
    print("✅ Successfully loaded API Key")
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=OPENROUTER_API_KEY,
    )


def load_prompt(filename: str) -> str:
    """Load a prompt from a file."""
    prompt_path = os.path.join(os.path.dirname(__file__), "prompts", filename)
    with open(prompt_path, "r") as f:
        return f.read().strip()
    

def call_llm(prompt: str, query: str) -> str:
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": query}
            ],
            temperature=0,
            max_tokens=500
        )
        
        return response.choices[0].message.content

    except Exception as e:
        return f"An error occurred: {str(e)}"


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python main.py \"<customer query>\"")
        sys.exit(1)

    user_input = sys.argv[1]
    print(f"\n📩 Customer Query: {user_input}\n")

    interpret_prompt = load_prompt("1_interpret_intent.txt")
    categorize_prompt = load_prompt("2_categorize_complaint.txt")
    choose_category_prompt = load_prompt("3_choose_appropriate_category.txt")
    extract_details_prompt = load_prompt("4_extract_details.txt")
    generate_response_prompt = load_prompt("5_generate_response.txt")

    print("🔍 Step 1 — Interpreting customer intent...")
    intent = call_llm(interpret_prompt, user_input)
    print(f"Intent: {intent}\n")

    print("🗂️  Step 2 — Mapping to possible categories...")
    possible_categories = call_llm(categorize_prompt, intent)
    print(f"Possible Categories: {possible_categories}\n")

    print("✅ Step 3 — Choosing the most appropriate category...")
    chosen_category = call_llm(
        choose_category_prompt,
        f"Customer Query: {user_input}\nCustomer Intent: {intent}\nPossible Categories: {possible_categories}"
    )
    print(f"Chosen Category: {chosen_category}\n")

    print("📋 Step 4 — Extracting additional details...")
    extracted_details = call_llm(
        extract_details_prompt,
        f"Customer Query: {user_input}\nChosen Category: {chosen_category}"
    )
    print(f"Extracted Details:\n{extracted_details}\n")

    print("💬 Step 5 — Generating response...")
    final_response = call_llm(
        generate_response_prompt,
        f"Customer Query: {user_input}\nCustomer Intent: {intent}\nChosen Category: {chosen_category}\nExtracted Details: {extracted_details}"
    )

    print("=" * 50)
    print("🏦 Final Response to Customer:")
    print(final_response)
    print("=" * 50)



    

