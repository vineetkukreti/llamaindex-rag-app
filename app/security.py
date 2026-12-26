"""Response headers for the chat UI.

Kept free of FastAPI imports so the browser tests can serve the page with the
exact policy that ships.
"""

# The page shows text from uploaded documents, which is untrusted. app.js renders
# it as text; this policy is the second line of defence, so that markup which does
# reach the DOM still cannot run inline scripts or event handlers, load remote
# resources, or fetch from another origin. Styles are inline in index.html.
CONTENT_SECURITY_POLICY = "; ".join(
    [
        "default-src 'none'",
        "script-src 'self'",
        "style-src 'unsafe-inline'",
        "connect-src 'self'",
        "base-uri 'none'",
        "form-action 'none'",
        "frame-ancestors 'none'",
    ]
)

UI_HEADERS = {
    "Content-Security-Policy": CONTENT_SECURITY_POLICY,
    "X-Content-Type-Options": "nosniff",
}
