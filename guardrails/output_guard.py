import re
from urllib.parse import urlparse


# Approved website domains
ALLOWED_DOMAINS = {
    "zomato.com",
    "www.zomato.com",
    "zomato.com"
}


def mask_personal_data(text):

    # Mask 16-digit card-like numbers first
    text = re.sub(
        r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)",
        "[CARD NUMBER MASKED]",
        text
    )

    # Mask email addresses
    text = re.sub(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
        "[EMAIL MASKED]",
        text
    )

    # Mask ten-digit mobile numbers
    text = re.sub(
        r"(?<!\d)\d{10}(?!\d)",
        "[MOBILE NUMBER MASKED]",
        text
    )

    return text


def is_allowed_domain(url):

    if url.lower().startswith("www."):
        url = "https://" + url

    parsed = urlparse(url)
    domain = parsed.netloc.lower().split(":")[0]

    return (
        domain in ALLOWED_DOMAINS
        or any(
            domain.endswith("." + allowed)
            for allowed in ALLOWED_DOMAINS
        )
    )


def remove_unapproved_links(text):

    url_pattern = r"https?://[^\s]+|www\.[^\s]+"

    def replace_link(match):

        url = match.group(0)

        # Ignore trailing punctuation when checking the URL
        clean_url = url.rstrip(".,!?;:)")

        punctuation = url[len(clean_url):]

        if is_allowed_domain(clean_url):
            return url

        return "[LINK REMOVED]" + punctuation

    return re.sub(url_pattern, replace_link, text)


def apply_output_guard(text):

    text = mask_personal_data(text)
    text = remove_unapproved_links(text)

    return text
