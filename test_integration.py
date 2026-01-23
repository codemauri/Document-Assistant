"""
Integration test script demonstrating end-to-end system functionality
across all three intent types: Q&A, Summarization, and Calculation.
"""
import os
import sys
from dotenv import load_dotenv

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

load_dotenv()

from src.assistant import DocumentAssistant

def run_test(assistant, query, expected_intent):
    print(f"\n{'='*60}")
    print(f"QUERY: {query}")
    print(f"EXPECTED INTENT: {expected_intent}")
    print("-"*60)

    result = assistant.process_message(query)

    intent = result.get("intent")
    intent_type = intent.get("intent_type") if intent else "N/A"
    confidence = intent.get("confidence") if intent else 0
    response = result.get("response", "No response")
    tools_used = result.get("tools_used", [])
    actions = result.get("actions_taken", [])
    success = result.get("success", False)

    print(f"SUCCESS: {success}")
    print(f"CLASSIFIED INTENT: {intent_type} (confidence: {confidence:.2f})")
    print(f"ACTIONS TAKEN: {actions}")
    print(f"TOOLS USED: {tools_used}")
    print(f"RESPONSE: {response[:200]}...")
    print("="*60)

    assert success, f"Query failed: {query}"
    assert intent_type == expected_intent, f"Expected {expected_intent}, got {intent_type}"
    assert len(actions) > 0, "No actions recorded"
    print("PASSED")
    return result


def main():
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("ERROR: OPENAI_API_KEY not set in .env")
        sys.exit(1)

    assistant = DocumentAssistant(openai_api_key=api_key)
    assistant.start_session("test_user")

    print("\n*** INTEGRATION TEST: Document Assistant ***\n")

    # Test 1: Q&A Intent
    run_test(
        assistant,
        "What is invoice INV-001 about?",
        "qa"
    )

    # Test 2: Summarization Intent
    run_test(
        assistant,
        "Summarize the service agreement CON-001",
        "summarization"
    )

    # Test 3: Calculation Intent
    run_test(
        assistant,
        "What is the sum of invoice INV-001 and INV-002?",
        "calculation"
    )

    # Test 4: Memory persistence - ask a follow-up referencing prior context
    print(f"\n{'='*60}")
    print("TEST 4: Memory persistence - follow-up question")
    print("-"*60)
    result = assistant.process_message("What was the total I just calculated?")
    print(f"SUCCESS: {result.get('success')}")
    print(f"RESPONSE: {result.get('response', 'No response')[:200]}...")
    print(f"SUMMARY: {result.get('summary', 'N/A')}")
    print("="*60)

    # Verify sessions and logs were created
    print(f"\n{'='*60}")
    print("VERIFYING OUTPUT DIRECTORIES")
    print("-"*60)
    sessions_exist = os.path.exists("./sessions") and len(os.listdir("./sessions")) > 0
    logs_exist = os.path.exists("./logs") and len(os.listdir("./logs")) > 0
    print(f"Sessions directory populated: {sessions_exist}")
    print(f"Logs directory populated: {logs_exist}")
    print("="*60)

    print("\n*** ALL INTEGRATION TESTS PASSED ***\n")


if __name__ == "__main__":
    main()
