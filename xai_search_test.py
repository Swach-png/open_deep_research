import asyncio
import os
import sys

# Add the src directory to the Python path to allow for direct imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), 'src')))

try:
    from open_deep_research.utils import xai_live_search
except ImportError as e:
    print(f"Error: Failed to import the tool. Make sure you are running this script from the 'open_deep_research' directory.")
    print(f"Details: {e}")
    sys.exit(1)

# Optional: load .env file if present
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    print("Warning: python-dotenv not found. Relying on manually set environment variables.")
    pass

async def main():
    """
    A simple async function to test the xai_live_search tool.
    """
    print("--- Testing xAI Live Search Tool ---")

    # 1. Check for API Key
    if not os.getenv("XAI_API_KEY"):
        print("\nERROR: The 'XAI_API_KEY' environment variable is not set.")
        print("Please set it in your environment or in a '.env' file to run this test.")
        return

    # 2. Define test query and parameters
    test_query = "What are the latest updates from xAI and Grok?"
    # You can customize these parameters for your test
    test_params = {
        "query": test_query,
        "included_x_handles": ["xai", "grok"], 
        "max_search_results": 3
    }

    print(f"\nExecuting search with the following parameters:")
    print(f"  Query: {test_params['query']}")
    print(f"  Included Handles: {test_params.get('included_x_handles')}")
    print(f"  Max Results: {test_params.get('max_search_results')}")
    print("\n----------------------------------------")

    # 3. Call the tool
    try:
        # LangChain tools now expect a single dictionary argument.
        # We use 'invoke' which is the standard way to call tools.
        result = await xai_live_search.ainvoke(test_params)
        print("\n--- Tool Output ---")
        print(result)
        print("\n-------------------")
    except Exception as e:
        print(f"\nAn unexpected error occurred during the test: {e}")

    print("\n--- Test Complete ---")


if __name__ == "__main__":
    # Ensure the script is run from the correct directory
    if not os.path.exists('src/open_deep_research'):
        print("Error: This script must be run from the 'open_deep_research' project root directory.")
        sys.exit(1)
        
    asyncio.run(main())
