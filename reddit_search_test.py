import argparse
import json
import os
import secrets
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlparse, parse_qs

import requests
from requests.auth import HTTPBasicAuth

# Optional: load .env file if present so env vars set there are available to os.getenv
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass


class OAuthCallbackHandler(BaseHTTPRequestHandler):
    """
    Simple HTTP handler to capture the OAuth authorization code from Reddit.
    Stores results on the server instance for the main thread to consume.
    """
    def do_GET(self):
        parsed_url = urlparse(self.path)
        query = parse_qs(parsed_url.query)

        server_state = getattr(self.server, "expected_state", None)
        received_state = (query.get("state", [None])[0])

        if server_state and received_state != server_state:
            self.server.auth_error = f"State mismatch. Expected {server_state}, got {received_state}"
            self._write_response(400, "State mismatch. You can close this window.")
            threading.Thread(target=self.server.shutdown, daemon=True).start()
            return

        if "error" in query:
            self.server.auth_error = query.get("error", ["unknown_error"])[0]
            self._write_response(400, "Authorization error. You can close this window.")
            threading.Thread(target=self.server.shutdown, daemon=True).start()
            return

        auth_code = query.get("code", [None])[0]
        if not auth_code:
            self._write_response(400, "Missing authorization code. You can close this window.")
            threading.Thread(target=self.server.shutdown, daemon=True).start()
            return

        self.server.auth_code = auth_code
        self._write_response(200, "Reddit authorization successful. You can close this window.")
        threading.Thread(target=self.server.shutdown, daemon=True).start()

    def log_message(self, format, *args):
        return

    def _write_response(self, status_code: int, message: str):
        content = f"<html><body><h3>{message}</h3></body></html>".encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)


def start_local_server(redirect_uri: str, expected_state: str) -> HTTPServer:
    parsed = urlparse(redirect_uri)
    requested_port = parsed.port or 8080
    host_candidates = [parsed.hostname] if parsed.hostname else []
    host_candidates.extend(["127.0.0.1", "0.0.0.0", "localhost"])

    last_exc = None
    for host in host_candidates:
        try:
            class ReusableHTTPServer(HTTPServer):
                allow_reuse_address = True

            httpd = ReusableHTTPServer((host, requested_port), OAuthCallbackHandler)
            httpd.expected_state = expected_state
            httpd.auth_code = None
            httpd.auth_error = None

            thread = threading.Thread(target=httpd.serve_forever, daemon=True)
            thread.start()
            return httpd
        except OSError as e:
            last_exc = e
            continue
    if last_exc:
        raise last_exc
    raise OSError("Failed to bind local callback server")


def build_authorize_url(client_id: str, redirect_uri: str, state: str, scope: str) -> str:
    from urllib.parse import urlencode
    base = "https://www.reddit.com/api/v1/authorize"
    params = {
        "client_id": client_id, "response_type": "code", "state": state,
        "redirect_uri": redirect_uri, "duration": "permanent", "scope": scope,
    }
    return f"{base}?{urlencode(params)}"


def exchange_code_for_token(client_id: str, client_secret: str, code: str, redirect_uri: str, user_agent: str) -> dict:
    token_url = "https://www.reddit.com/api/v1/access_token"
    headers = {"User-Agent": user_agent}
    data = {"grant_type": "authorization_code", "code": code, "redirect_uri": redirect_uri}
    resp = requests.post(token_url, headers=headers, data=data, auth=HTTPBasicAuth(client_id, client_secret), timeout=30)
    if resp.status_code != 200:
        raise RuntimeError(f"Token exchange failed: {resp.status_code} {resp.text}")
    return resp.json()


def refresh_access_token(client_id: str, client_secret: str, refresh_token: str, user_agent: str) -> dict:
    token_url = "https://www.reddit.com/api/v1/access_token"
    headers = {"User-Agent": user_agent}
    data = {"grant_type": "refresh_token", "refresh_token": refresh_token}
    resp = requests.post(token_url, headers=headers, data=data, auth=HTTPBasicAuth(client_id, client_secret), timeout=30)
    if resp.status_code != 200:
        raise RuntimeError(f"Refresh token request failed: {resp.status_code} {resp.text}")
    return resp.json()


def save_refresh_token_file(path: str, refresh_token: str):
    try:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"refresh_token": refresh_token}, fh)
    except Exception as e:
        print(f"Warning: failed to save refresh token to {path}: {e}")


def load_refresh_token_file(path: str) -> str:
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
            return data.get("refresh_token")
    except Exception:
        return None


def reddit_search(access_token: str, user_agent: str, query: str, limit: int, sort: str, time_filter: str):
    url = "https://oauth.reddit.com/search"
    headers = {"Authorization": f"bearer {access_token}", "User-Agent": user_agent}
    params = {
        "q": query, "limit": str(limit), "sort": sort, "t": time_filter, "type": "link",
        "include_over_18": "on", "sr_detail": "false", "restrict_sr": "false",
    }
    resp = requests.get(url, headers=headers, params=params, timeout=30)
    if resp.status_code != 200:
        raise RuntimeError(f"Search request failed: {resp.status_code} {resp.text}")
    return resp.json()

# ### START: NEW FUNCTION ###
def fetch_comments(access_token: str, user_agent: str, subreddit: str, post_id: str):
    """Fetches the comment thread for a specific post."""
    url = f"https://oauth.reddit.com/r/{subreddit}/comments/{post_id}"
    headers = {
        "Authorization": f"bearer {access_token}",
        "User-Agent": user_agent,
    }
    # Parameters can be added to control comment limit, depth, sort, etc.
    # e.g., params = {"limit": "100", "depth": "5", "sort": "top"}
    params = {"sort": "top"} 
    resp = requests.get(url, headers=headers, params=params, timeout=30)
    if resp.status_code != 200:
        raise RuntimeError(f"Comment fetch failed: {resp.status_code} {resp.text}")
    return resp.json()
# ### END: NEW FUNCTION ###


def print_results(search_json: dict, raw: bool):
    if raw:
        print(json.dumps(search_json, indent=2))
        return
    data = search_json.get("data", {})
    children = data.get("children", [])
    if not children:
        print("No results.")
        return
    for idx, child in enumerate(children, start=1):
        post = child.get("data", {})
        title = post.get("title", "<no title>")
        subreddit = post.get("subreddit", "?")
        score = post.get("score", 0)
        permalink = post.get("permalink", "")
        url = post.get("url_overridden_by_dest") or post.get("url") or ""
        author = post.get("author", "?")
        print(f"{idx}. r/{subreddit} | {title}\n   by u/{author} | score {score}\n   url: {url}\n   link: https://reddit.com{permalink}\n")

# ### START: NEW FUNCTION ###
def print_comments(comments_json, raw: bool):
    """Recursively prints comments in a nested format."""
    if raw:
        print(json.dumps(comments_json, indent=2))
        return

    # The API returns a list where the first element is the post data
    # and the second is a listing of the top-level comments.
    post_data = comments_json[0]['data']['children'][0]['data']
    comments_data = comments_json[1]['data']['children']

    print("--- POST ---")
    print(f"Title: {post_data.get('title')}")
    print(f"Author: u/{post_data.get('author')}")
    print(f"Score: {post_data.get('score')}")
    if post_data.get('selftext'):
        print(f"Body:\n{post_data.get('selftext')}")
    print("------------\n")

    def _recursive_print(comments, indent=0):
        for comment in comments:
            # 'more' objects represent collapsed threads
            if comment.get("kind") == "more":
                print(f"{'  ' * indent}└─ [more replies...]")
                continue
            
            data = comment.get("data", {})
            author = data.get("author", "[deleted]")
            body = data.get("body", "[deleted]")
            score = data.get("score", 0)
            
            # Print comment with indentation
            print(f"{'  ' * indent}└─ u/{author} (score: {score})")
            for line in body.splitlines():
                print(f"{'  ' * (indent + 1)}| {line}")
            print("") # Newline for spacing

            # Recurse for replies
            replies = data.get("replies")
            if replies and replies != "":
                _recursive_print(replies["data"]["children"], indent + 1)
    
    print("--- COMMENTS ---")
    _recursive_print(comments_data)
# ### END: NEW FUNCTION ###


def main():
    parser = argparse.ArgumentParser(description="Search Reddit and fetch comments for a chosen post.")
    # (Argument parsing remains the same, except for one addition)
    parser.add_argument("--client-id", dest="client_id", default=os.getenv("REDDIT_CLIENT_ID"), help="Reddit app client ID (env: REDDIT_CLIENT_ID)")
    parser.add_argument("--client-secret", dest="client_secret", default=os.getenv("REDDIT_CLIENT_SECRET"), help="Reddit app client secret (env: REDDIT_CLIENT_SECRET)")
    parser.add_argument("--redirect-uri", dest="redirect_uri", default=os.getenv("REDDIT_REDIRECT_URI", "http://localhost:8080"), help="Redirect URI registered in the Reddit app")
    parser.add_argument("--user-agent", dest="user_agent", default=os.getenv("REDDIT_USER_AGENT", "ValyouuSocialTrends/0.1 (contact: swachhith.b@valyouu.com)"), help="User-Agent to send to Reddit API")
    parser.add_argument("--query", dest="query", default="openai", help="Search query")
    parser.add_argument("--limit", dest="limit", type=int, default=5, help="Number of results to fetch (max 100)")
    parser.add_argument("--sort", dest="sort", default="relevance", choices=["relevance", "hot", "top", "new", "comments"])
    parser.add_argument("--time", dest="time_filter", default="all", choices=["hour", "day", "week", "month", "year", "all"], help="Time filter for sort=top/new")
    parser.add_argument("--raw", dest="raw", action="store_true", help="Print raw JSON response for both search and comments")

    args = parser.parse_args()

    if not args.client_id or not args.client_secret:
        print("ERROR: Missing client credentials.", file=sys.stderr)
        sys.exit(1)

    # ### START: MODIFIED OAUTH AND SEARCH FLOW ###
    state = secrets.token_urlsafe(16)
    # The 'identity' scope is needed to see your own account details, but 'read' is sufficient for public content
    scope = "read"
    refresh_path = os.getenv("REDDIT_REFRESH_FILE", "reddit_refresh.json")
    saved_refresh = load_refresh_token_file(refresh_path)

    access_token = None

    if saved_refresh:
        print("Found saved refresh token; attempting to refresh access token...")
        try:
            tk = refresh_access_token(args.client_id, args.client_secret, saved_refresh, args.user_agent)
            access_token = tk.get("access_token")
            if access_token:
                print("Refreshed access token successfully.")
        except Exception as e:
            print(f"Refresh failed, falling back to full authorization flow: {e}")

    if not access_token:
        try:
            server = start_local_server(args.redirect_uri, state)
        except OSError as e:
            print(f"ERROR: Could not start local server on {args.redirect_uri}. Is the port in use?\n{e}", file=sys.stderr)
            sys.exit(1)

        auth_url = build_authorize_url(args.client_id, args.redirect_uri, state, scope)
        print(f"Opening browser for Reddit authorization...\nIf it does not open, visit this URL manually:\n{auth_url}\n")
        webbrowser.open(auth_url, new=1)

        print("Waiting for authorization callback...")
        for _ in range(300):
            if getattr(server, "auth_error", None):
                print(f"Authorization error: {server.auth_error}", file=sys.stderr)
                sys.exit(1)
            if getattr(server, "auth_code", None):
                break
            time.sleep(1)
        
        if not getattr(server, "auth_code", None):
            print("Timed out waiting for authorization code.", file=sys.stderr)
            sys.exit(1)
        
        code = server.auth_code
        print("Received authorization code. Exchanging for access token...")

        token = exchange_code_for_token(args.client_id, args.client_secret, code, args.redirect_uri, args.user_agent)
        access_token = token.get("access_token")
        refresh_token = token.get("refresh_token")

        if not access_token:
            print(f"Failed to get access token: {json.dumps(token, indent=2)}", file=sys.stderr)
            sys.exit(1)
        
        if refresh_token:
            save_refresh_token_file(refresh_path, refresh_token)
            print(f"Saved refresh token to {refresh_path}")

    # --- Search, Select, and Fetch Comments ---
    print("\nAccess token acquired. Performing search...")
    search_result = reddit_search(access_token, args.user_agent, args.query, args.limit, args.sort, args.time_filter)

    if args.raw:
        # If raw is requested, just dump the search results and exit.
        print_results(search_result, True)
        return

    posts = search_result.get("data", {}).get("children", [])
    if not posts:
        print("No search results found.")
        return

    print("--- SEARCH RESULTS ---")
    print_results(search_result, False)

    # Prompt user to select a post
    while True:
        try:
            choice = input(f"Enter the number of the post to fetch comments for (1-{len(posts)}), or 'q' to quit: ")
            if choice.lower() == 'q':
                return
            choice_idx = int(choice) - 1
            if 0 <= choice_idx < len(posts):
                selected_post = posts[choice_idx]['data']
                break
            else:
                print("Invalid number. Please try again.")
        except ValueError:
            print("Invalid input. Please enter a number.")
    
    post_id = selected_post.get("id")
    subreddit = selected_post.get("subreddit")

    print(f"\nFetching comments for post '{selected_post.get('title')}' from r/{subreddit}...")
    try:
        comments = fetch_comments(access_token, args.user_agent, subreddit, post_id)
        # We re-use the --raw flag for printing comments as well
        print_comments(comments, args.raw)
    except Exception as e:
        print(f"An error occurred while fetching comments: {e}", file=sys.stderr)
        sys.exit(1)
    # ### END: MODIFIED OAUTH AND SEARCH FLOW ###


if __name__ == "__main__":
    main()