 # chatbot/app.py
import os
import time
import uuid
import logging
import asyncio
import random
import hashlib
import pathlib
import contextlib
import json
import html
import re
from typing import List, Dict, Any, Optional, Tuple
from concurrent.futures import ThreadPoolExecutor
from fastapi import FastAPI, Request, HTTPException, status
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, constr
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.concurrency import run_in_threadpool

# Gemini API Integration
import google.generativeai as genai

# Optional dependencies
try:
    import aioredis
    REDIS_AVAILABLE = True
except ImportError:
    aioredis = None
    REDIS_AVAILABLE = False
    print("aioredis not found. Redis caching will be unavailable.")

try:
    from slowapi import Limiter, _rate_limit_exceeded_handler
    from slowapi.util import get_remote_address
    from slowapi.errors import RateLimitExceeded
    SLOWAPI_AVAILABLE = True
except ImportError:
    Limiter = None
    RateLimitExceeded = None
    get_remote_address = None
    SLOWAPI_AVAILABLE = False
    print("slowapi not found. Advanced rate limiting will be unavailable.")

# Additional for scraping
import aiohttp
from bs4 import BeautifulSoup
import serpapi
from playwright.async_api import async_playwright

# -------------------------
# Configuration
# -------------------------
ENV = os.environ.copy()
CONFIG = {
    "REDIS_URL": ENV.get("REDIS_URL", ""),
    "CACHE_TTL": int(ENV.get("CACHE_TTL", "300")),
    "GENERATE_TIMEOUT": float(ENV.get("GENERATE_TIMEOUT", "60.0")),
    "SEARCH_TIMEOUT": float(ENV.get("SEARCH_TIMEOUT", "20.0")),
    "SIMULATED_SEARCH_LATENCY": float(ENV.get("SIMULATED_SEARCH_LATENCY", "1.5")),
    "MAX_MESSAGE_LENGTH": int(ENV.get("MAX_MESSAGE_LENGTH", "1000")),
    "MAX_WORKERS": int(ENV.get("MAX_WORKERS", "16")),
    "RATE_LIMIT": ENV.get("RATE_LIMIT", "10/minute"),
    "CORS_ORIGINS": ENV.get("CORS_ORIGINS", "*"),
    "ENV": ENV.get("ENV", "development"),
    "CACHE_CLEAR_KEY": ENV.get("CACHE_CLEAR_KEY", ""),
    "TRUSTED_PROXY_COUNT": int(ENV.get("TRUSTED_PROXY_COUNT", "1")),
    "GEMINI_API_KEY": ENV.get("GEMINI_API_KEY", ""),
    "GEMINI_MODEL_NAME": ENV.get("GEMINI_MODEL_NAME", "gemini-1.5-pro-latest"),
    "GEMINI_IMAGE_MODEL_NAME": ENV.get("GEMINI_IMAGE_MODEL_NAME", "gemini-1.5-pro-latest"),
    "SERPAPI_KEY": ENV.get("SERPAPI_KEY", ""),
    "SERPAPI_KEY": ENV.get("SERPAPI_KEY", ""),
    "SCRAPE_TIMEOUT": float(ENV.get("SCRAPE_TIMEOUT", "20.0")),
    "MAX_CONCURRENT_REQUESTS": int(ENV.get("MAX_CONCURRENT_REQUESTS", "5")),
    "FLIPKART_AFFILIATE_ID": ENV.get("FLIPKART_AFFILIATE_ID", ""),
    "FLIPKART_AFFILIATE_TOKEN": ENV.get("FLIPKART_AFFILIATE_TOKEN", ""),
    "AMAZON_ASSOCIATE_TAG": ENV.get("AMAZON_ASSOCIATE_TAG", ""),
    "AMAZON_ACCESS_KEY": ENV.get("AMAZON_ACCESS_KEY", ""),
    "AMAZON_SECRET_KEY": ENV.get("AMAZON_SECRET_KEY", ""),
    "MAX_INPUT_LENGTH": int(ENV.get("MAX_INPUT_LENGTH", "20000")),
}

if CONFIG["ENV"] == "production":
    for key in ["GEMINI_API_KEY", "SERPAPI_KEY", "FLIPKART_AFFILIATE_ID",
                "FLIPKART_AFFILIATE_TOKEN", "AMAZON_ACCESS_KEY", "AMAZON_SECRET_KEY",
                "AMAZON_ASSOCIATE_TAG"]:
        if not CONFIG.get(key):
            print(f"Warning: {key} is not set in production environment. Some features may be disabled.")

# -------------------------
# Logging
# -------------------------
import contextvars
reqid_var: contextvars.ContextVar[str] = contextvars.ContextVar('reqid', default='SYSTEM')

class ContextFilter(logging.Filter):
    def filter(self, record):
        record.reqid = reqid_var.get()
        return True

logging.basicConfig(
    level=logging.INFO if CONFIG["ENV"] == "production" else logging.DEBUG,
    format="%(asctime)s %(levelname)s reqid=%(reqid)s %(name)s %(message)s"
)
logger = logging.getLogger("fashion-app")
logger.addFilter(ContextFilter())

# -------------------------
# Gemini Setup
# -------------------------
if not CONFIG["GEMINI_API_KEY"]:
    logger.error("GEMINI_API_KEY is not set. Gemini features will be unavailable.")
else:
    genai.configure(api_key=CONFIG["GEMINI_API_KEY"])
    try:
        text_model = genai.GenerativeModel(CONFIG["GEMINI_MODEL_NAME"])
        image_model = genai.GenerativeModel(CONFIG["GEMINI_IMAGE_MODEL_NAME"])
        logger.info(f"Gemini models initialized: {CONFIG['GEMINI_MODEL_NAME']}")
    except Exception as e:
        logger.exception(f"Failed to initialize Gemini models with provided API key: {e}")

EXECUTOR = ThreadPoolExecutor(max_workers=CONFIG["MAX_WORKERS"])

# -------------------------
# Cache
# -------------------------
class TTLCacheFallback:
    def __init__(self, ttl: int = 300):
        self._data = {}
        self._ttl = ttl
        self._lock = asyncio.Lock()
    
    async def get(self, key: str):
        async with self._lock:
            v = self._data.get(key)
            if not v:
                return None
            value, expires = v
            if time.time() > expires:
                del self._data[key]
                return None
            return value
    
    async def set(self, key: str, value, ttl: Optional[int] = None):
        async with self._lock:
            exp = time.time() + (ttl or self._ttl)
            self._data[key] = (value, exp)
    
    async def clear(self):
        async with self._lock:
            self._data.clear()

redis = None
cache = None

@contextlib.asynccontextmanager
async def lifespan(app: FastAPI):
    global redis, cache
    if CONFIG["REDIS_URL"] and REDIS_AVAILABLE:
        try:
            redis = await aioredis.from_url(
                CONFIG["REDIS_URL"],
                encoding="utf-8",
                decode_responses=True,
                max_connections=50,
                retry_on_timeout=True,
                socket_keepalive=True,
            )
            logger.info("Connected to Redis")
        except Exception as e:
            logger.exception("Redis connection failed; falling back to in-memory cache", exc_info=e)
            cache = TTLCacheFallback(ttl=CONFIG["CACHE_TTL"])
    else:
        cache = TTLCacheFallback(ttl=CONFIG["CACHE_TTL"])
        logger.info("Redis is not configured or aioredis not available; using in-memory cache")
    yield
    EXECUTOR.shutdown(wait=True)
    if redis:
        await redis.close()
        logger.info("Redis connection closed.")

# -------------------------
# App Setup
# -------------------------
app = FastAPI(
    title="AI Fashion Chatbot",
    version="1.0.0",
    docs_url="/docs" if CONFIG["ENV"] != "production" else None,
    redoc_url="/redoc" if CONFIG["ENV"] != "production" else None,
    lifespan=lifespan
)

BASE_DIR = pathlib.Path(__file__).parent
STATIC_DIR = BASE_DIR / "static"
TEMPLATES_DIR = BASE_DIR / "templates"

if not STATIC_DIR.is_dir():
    logger.warning(f"Static directory '{STATIC_DIR}' does not exist.")

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
templates = Jinja2Templates(directory=TEMPLATES_DIR)

origins = [o.strip() for o in CONFIG["CORS_ORIGINS"].split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins if CONFIG["CORS_ORIGINS"] != "*" else ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-Request-ID"],
    max_age=3600,
)

class RequestIDMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        reqid = str(uuid.uuid4())
        request.state.reqid = reqid
        token = reqid_var.set(reqid)
        try:
            response = await call_next(request)
            response.headers["X-Request-ID"] = reqid
            return response
        finally:
            reqid_var.reset(token)

app.add_middleware(RequestIDMiddleware)

# Rate limiting
limiter = None
if SLOWAPI_AVAILABLE:
    limiter = Limiter(key_func=get_remote_address, default_limits=[CONFIG["RATE_LIMIT"]])
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
else:
    logger.info("slowapi not installed — using simple rate limiter")
    _simple_rate = {}
    _rate_lock = asyncio.Lock()

    async def simple_rate_limit(key: str, limit: int = 10, period: int = 60) -> bool:
        now = int(time.time())
        window = now // period
        async with _rate_lock:
            _simple_rate = {k: v for k, v in _simple_rate.items() if k.split(":")[1] == str(window)}
            hashed_key = hashlib.sha256(f"{key}:{window}".encode()).hexdigest()
            cnt = _simple_rate.get(hashed_key, 0)
            if cnt >= limit:
                return False
            _simple_rate[hashed_key] = cnt + 1
            return True

# -------------------------
# Models
# -------------------------
class ChatRequest(BaseModel):
    message: constr(strip_whitespace=True, min_length=1, max_length=CONFIG["MAX_MESSAGE_LENGTH"])

class ChatResponse(BaseModel):
    text_response: str
    image_url: str
    comparison_table: str

# -------------------------
# Utilities
# -------------------------
STYLE_PATTERN = re.compile(r'\b(dress|skirt|gown|shirt|top|blouse|t-shirt|pants|jeans|trousers|shorts|suit|formal|casual|summer|office|elegant|chic|boho|vintage|sporty|ethnic|saree|kurta|lehenga)\b', re.IGNORECASE)
COLOR_PATTERN = re.compile(r'\b(red|blue|black|white|green|yellow|pink|orange|purple|navy|beige|gray|grey|brown|gold|silver|maroon|teal|olive|indigo|cream|fuchsia)\b', re.IGNORECASE)
OCCASION_PATTERN = re.compile(r'\b(party|wedding|work|office|casual|gym|beach|night out|festival|ethnic wear|festive|everyday)\b', re.IGNORECASE)

def truncate_prompt(text: str, max_chars: int = CONFIG["MAX_INPUT_LENGTH"]) -> str:
    if len(text) <= max_chars:
        return text
    logger.warning(f"Truncating prompt from {len(text)} chars to {max_chars} chars.")
    return text[:max_chars] + " ... [truncated due to length]"

async def summarize_long_description(description: str, request_id: str) -> str:
    if len(description) > 2000:
        try:
            prompt = (
                f"The user's query is very long. Summarize this fashion query concisely, "
                f"keeping all key details like style, colors, occasion, and specific garment types "
                f"relevant for an Indian market fashion bot. "
                f"Original query: '{truncate_prompt(description, 10000)}'"
            )
            response = await run_in_threadpool(text_model.generate_content, prompt, timeout=CONFIG["GENERATE_TIMEOUT"])
            return response.text.strip()
        except Exception as e:
            logger.error(f"Failed to summarize long description: {e}", extra={"reqid": request_id})
            return truncate_prompt(description, 5000)
    return description

async def clean_description(description: str, request_id: str) -> str:
    summarized = await summarize_long_description(description, request_id)
    try:
        prompt = (
            f"Clean, correct, and refine this fashion query for the Indian market. "
            f"Fix any misspellings, grammar errors, and make it concise and clear. "
            f"Retain specific fashion details like garment type, style, colors, and occasion. "
            f"Original (possibly summarized) query: '{truncate_prompt(summarized)}'"
        )
        response = await run_in_threadpool(text_model.generate_content, prompt, timeout=CONFIG["GENERATE_TIMEOUT"])
        return response.text.strip()
    except Exception as e:
        logger.error(f"Failed to clean description using Gemini: {e}", extra={"reqid": request_id})
        return summarized

async def extract_keywords(description: str, request_id: str) -> Dict[str, Any]:
    try:
        prompt = (
            f"From this cleaned fashion description for the Indian market: '{truncate_prompt(description)}', "
            f"extract the following details: "
            f"style (e.g., 'dress', 'casual', 'saree', or 'general' if vague), "
            f"colors (as a JSON list, e.g., ['red', 'blue'], empty if none), "
            f"occasion (e.g., 'party', 'wedding', 'everyday', or 'any' if vague). "
            f"Output in strict JSON format only: {{'style': 'str', 'colors': ['list'], 'occasion': 'str'}}. "
            f"Do not include any other text."
        )
        response = await run_in_threadpool(text_model.generate_content, prompt, timeout=CONFIG["GENERATE_TIMEOUT"])
        json_str = response.text.strip()
        
        if json_str.startswith("```json"):
            json_str = json_str.split("```json")[1].split("```")[0].strip()
        elif json_str.startswith("```"):
            json_str = json_str.split("```")[1].strip()
        
        return json.loads(json_str)
    except Exception as e:
        logger.warning(f"Gemini keyword extraction failed: {e}. Falling back to regex.", extra={"reqid": request_id})
        desc_lower = description.lower()
        style_match = STYLE_PATTERN.search(desc_lower)
        style = style_match.group(1) if style_match else "general"
        colors = list(dict.fromkeys(COLOR_PATTERN.findall(desc_lower)))
        occasion_match = OCCASION_PATTERN.search(desc_lower)
        occasion = occasion_match.group(1) if occasion_match else "any"
        return {"style": style, "colors": colors, "occasion": occasion}

BRAND_POOLS = {
    "formal": ("Allen Solly", "ZARA", "H&M", "Raymond", "Van Heusen", "Louis Philippe"),
    "casual": ("Levi's", "Roadster", "H&M", "Pepe Jeans", "Wrangler", "Fabindia"),
    "summer": ("Roadster", "H&M", "ZARA", "Vero Moda", "Only", "Global Desi"),
    "office": ("Allen Solly", "ZARA", "Raymond", "Van Heusen", "Park Avenue"),
    "party": ("ZARA", "H&M", "Vero Moda", "Forever 21", "Missguided", "Kazo"),
    "wedding": ("Manyavar", "Sabyasachi", "Anita Dongre", "Tarun Tahiliani", "Mohey"),
    "ethnic": ("Manyavar", "Fabindia", "Global Desi", "Libas", "Biba", "W"),
    "saree": ("Nalli", "Kalamandir", "Pothys", "Fabindia"),
    "kurta": ("Fabindia", "Manyavar", "W", "Biba"),
    "lehenga": ("Manyavar", "Sabyasachi", "Anita Dongre"),
    "general": ("ZARA", "H&M", "Levi's", "Allen Solly", "Roadster", "Myntra Label", "Pantaloons", "Lifestyle"),
    "everyday": ("Roadster", "H&M", "Fabindia", "Max"),
}

SITES = ("Myntra", "Amazon", "Flipkart", "Ajio", "Nykaa Fashion", "Meesho", "Snapdeal")

SITE_SELECTORS = {
    "myntra": {
        "name": ["h1.pdp-title", "h1.product-title", "div.pdp-product-details h1"],
        "brand": ["h3.product-brand", "span.brand-name", "h1.pdp-title"],
        "price": ["span.pdp-price strong", "span.product-price", "div.pdp-price-info span.actual-price"],
        "reviews": ["span.index-countDesc", "span.review-count", "div.reviews-summary-secondary span"],
        "rating": ["div.index-overallRating div", "div.rating-value", "span.product-ratings-score"],
    },
    "flipkart": {
        "name": ["span.B_NuCI", "h1.product-title", "div._2WcEXe h1"],
        "brand": ["span.B_NuCI", "div._2WcEXe h1 span"],
        "price": ["div._30jeq3._1_WHN1", "span.product-price", "div.CEZ5Hk span"],
        "reviews": ["span._2_R_DZ", "span.review-count", "div.review-summary span._2_R_DZ"],
        "rating": ["div._3LWZlK", "div.avg-rating", "div._1BWGvX"],
    },
    "amazon": {
        "name": ["#productTitle", "#item_name", "h1#title"],
        "brand": ["#bylineInfo", "span.brand-name", "#sellerProfileTriggerId"],
        "price": ["#corePrice_feature_div .a-price-whole", ".a-price .a-offscreen", "#priceblock_ourprice"],
        "reviews": ["#acrCustomerReviewText", "span.review-count", "#reviews-count-text"],
        "rating": ["#acrPopover", "div.rating", "#avgRating span"],
    },
    "ajio": {
        "name": ["h1.prod-name", "h1.product-title", "div.prod-name"],
        "brand": ["span.brand-name", "div.prod-name-brand"],
        "price": ["span.prod-sp", "span.product-price", "div.price-info span.actual-price"],
        "reviews": ["span.review-count", "div.ratings-num span"],
        "rating": ["div.avg-rating", "div.rating-value"],
    },
    "nykaa fashion": {
        "name": ["h1.product-title", "div.product-details-heading h1"],
        "brand": ["span.brand-name", "div.product-details-heading h2"],
        "price": ["span.product-price", "div.product-price-block span.current-price"],
        "reviews": ["span.review-count", "div.rating-review-details span.count"],
        "rating": ["div.rating", "div.average-rating"],
    },
    "meesho": {
        "name": ["p.Product__ProductTitle--_V72m", "h1"],
        "brand": ["p.Product__ProductTitle--_V72m", "span.Product__Brand--1j8n"],
        "price": ["div.Product__Price--_W0b", "span.Product__DiscountedPrice--26fC"],
        "reviews": ["span.Product__TotalReviews--3C4T"],
        "rating": ["span.Product__Rating--3s0O"],
    },
    "snapdeal": {
        "name": ["h1.pdp-e-i-head", "h1.product-title"],
        "brand": ["div.product-info-section span.comp-name"],
        "price": ["span.pdp-final-price", "span.payBlkBig"],
        "reviews": ["span.total-reviews"],
        "rating": ["span.rating-count"],
    },
    "unknown": {
        "name": ["h1", "h2", "h3", ".product-title", ".item-name", "[itemprop='name']"],
        "brand": ["[class*='brand']", "[itemprop='brand']"],
        "price": ["[class*='price']", "[itemprop='price']"],
        "reviews": ["[class*='review']", ".review-count"],
        "rating": ["[class*='rating']", ".star-rating"],
    }
}

# -------------------------
# Gemini Functions
# -------------------------
async def generate_text_response_with_gemini(user_message: str, request_id: str) -> str:
    try:
        cleaned = await clean_description(user_message, request_id)
        prompt = (
            f"The user is looking for fashion advice/outfit ideas for the Indian market. "
            f"Provide a friendly, concise, and engaging fashion suggestion (1-3 sentences) "
            f"based on this query: '{truncate_prompt(cleaned)}'. "
            f"Hint at product recommendations and a visual concept without explicitly saying 'I will show you an image'."
        )
        response = await run_in_threadpool(
            lambda: text_model.generate_content(prompt, safety_settings={'HARM_CATEGORY_DANGEROUS_CONTENT': 'BLOCK_NONE'}),
            timeout=CONFIG["GENERATE_TIMEOUT"]
        )
        return response.text
    except Exception as e:
        logger.error(f"Gemini text generation failed: {e}", extra={"reqid": request_id})
        return "I'm having trouble generating a fashion response right now. Please try rephrasing or wait a moment."

async def generate_image_with_gemini(description: str, request_id: str) -> str:
    try:
        cleaned = await clean_description(description, request_id)
        prompt = (
            f"Based on this fashion request for the Indian market: '{truncate_prompt(cleaned)}', "
            f"generate a short, highly detailed, realistic, and creative image generation prompt "
            f"suitable for an AI image generator. "
            f"Focus on the style, color, occasion, specific garments, cultural context (if any), "
            f"and any other relevant details, correcting any errors. "
            f"Ensure the prompt describes a full fashion outfit. "
            f"Example: 'A vibrant emerald green Kanchipuram silk saree with intricate gold Zari work, "
            f"draped elegantly on a woman for a festive Indian wedding ceremony, soft studio lighting, high fashion photography.'"
        )
        response = await run_in_threadpool(
            lambda: text_model.generate_content(prompt, safety_settings={'HARM_CATEGORY_DANGEROUS_CONTENT': 'BLOCK_NONE'}),
            timeout=CONFIG["GENERATE_TIMEOUT"]
        )
        image_prompt_text = response.text.strip()
        prompt_hash = hashlib.md5(image_prompt_text.encode()).hexdigest()
        image_url = f"https://picsum.photos/seed/{prompt_hash}/500/400"
        logger.info(f"Generated image prompt: '{image_prompt_text[:100]}...' Returning placeholder: {image_url}", extra={"reqid": request_id})
        return image_url
    except Exception as e:
        logger.error(f"Image prompt generation failed: {e}. Returning generic placeholder.", extra={"reqid": request_id})
        return "https://picsum.photos/seed/general/500/400"

# -------------------------
# API Integrations
# -------------------------
async def search_flipkart_affiliate(description: str, request_id: str) -> List[Dict[str, Any]]:
    if not (CONFIG["FLIPKART_AFFILIATE_ID"] and CONFIG["FLIPKART_AFFILIATE_TOKEN"]):
        logger.warning("Flipkart affiliate credentials missing. Skipping Flipkart API search.", extra={"reqid": request_id})
        return []
    try:
        cleaned = await clean_description(description, request_id)
        url = "https://affiliate-api.flipkart.net/affiliate/1.0/search.json"
        headers = {
            "Fk-Affiliate-Id": CONFIG["FLIPKART_AFFILIATE_ID"],
            "Fk-Affiliate-Token": CONFIG["FLIPKART_AFFILIATE_TOKEN"],
            "Accept": "application/json"
        }
        params = {"query": cleaned, "resultCount": 20}
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=CONFIG["SCRAPE_TIMEOUT"])) as session:
            async with session.get(url, headers=headers, params=params) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    products = []
                    for item in data.get("products", [])[:10]:
                        pb = item.get("productBaseInfoV1", {})
                        if pb:
                            products.append({
                                "site": "Flipkart",
                                "name": pb.get("title", "Unknown Product"),
                                "brand": pb.get("brand", "Unknown Brand"),
                                "price": f"₹{pb.get('flipkartSellingPrice', {}).get('amount', 'N/A')}",
                                "reviews": f"{pb.get('ratingCount', 0)} ratings ({pb.get('reviewCount', 0)} reviews)" if pb.get('ratingCount') else "No ratings",
                                "match_score": "90%",
                                "relevance_note": "High relevance from Flipkart API",
                                "inferred_color": "N/A",
                                "inferred_style": "N/A",
                                "link": pb.get("productUrl", "#"),
                                "is_best_match": False
                            })
                    logger.info(f"Found {len(products)} products from Flipkart API.", extra={"reqid": request_id})
                    return products
                else:
                    error_detail = await resp.text()
                    logger.warning(f"Flipkart API error: {resp.status} - {error_detail}", extra={"reqid": request_id})
                    return []
    except asyncio.TimeoutError:
        logger.error(f"Flipkart API call timed out after {CONFIG['SCRAPE_TIMEOUT']}s", extra={"reqid": request_id})
        return []
    except Exception as e:
        logger.error(f"Flipkart API exception: {e}", exc_info=True, extra={"reqid": request_id})
        return []

PAAPI_AVAILABLE = False
try:
    from paapi5_python_sdk.api.default_api import DefaultApi
    from paapi5_python_sdk.models.partner_type import PartnerType
    from paapi5_python_sdk.models.search_items_request import SearchItemsRequest, Resources
    from paapi5_python_sdk.models.search_items_response import SearchItemsResponse
    PAAPI_AVAILABLE = True
except ImportError:
    PAAPI_AVAILABLE = False
    logger.info("paapi5-python-sdk not installed; Amazon PA API disabled")

async def search_amazon_pa_api(description: str, request_id: str) -> List[Dict[str, Any]]:
    if not PAAPI_AVAILABLE or not (CONFIG["AMAZON_ACCESS_KEY"] and CONFIG["AMAZON_SECRET_KEY"] and CONFIG["AMAZON_ASSOCIATE_TAG"]):
        logger.warning("Amazon PA API credentials or SDK missing. Skipping Amazon API search.", extra={"reqid": request_id})
        return []
    try:
        cleaned = await clean_description(description, request_id)
        api_instance = DefaultApi(
            access_key=CONFIG["AMAZON_ACCESS_KEY"],
            secret_key=CONFIG["AMAZON_SECRET_KEY"],
            host="webservices.amazon.in",
            region="in"
        )
        search_resources = [
            Resources.ITEMINFO_TITLE,
            Resources.ITEMINFO_BYLINEINFO,
            Resources.OFFERS_LISTINGS_PRICE,
            Resources.CUSTOMERREVIEWS_COUNT,
            Resources.CUSTOMERREVIEWS_STARSSCORE,
            Resources.IMAGES_PRIMARY_MEDIUM
        ]
        request = SearchItemsRequest(
            partner_tag=CONFIG["AMAZON_ASSOCIATE_TAG"],
            partner_type=PartnerType.ASSOCIATES,
            keywords=cleaned,
            search_index="Apparel",
            item_count=10,
            resources=search_resources,
        )
        def sync_amazon_search():
            return api_instance.search_items(request)
        response: SearchItemsResponse = await asyncio.get_event_loop().run_in_executor(EXECUTOR, sync_amazon_search)
        products = []
        if response and response.search_items_response and response.search_items_response.items:
            for item in response.search_items_response.items:
                item_info = item.item_info
                offers = item.offers
                customer_reviews = item.customer_reviews
                brand_name = "Unknown Brand"
                if item_info and item_info.by_line_info and item_info.by_line_info.brand:
                    brand_name = item_info.by_line_info.brand.display_value
                elif item_info and item_info.by_line_info and item_info.by_line_info.manufacturer:
                    brand_name = item_info.by_line_info.manufacturer.display_value
                price_str = "N/A"
                if offers and offers.listings and offers.listings[0] and offers.listings[0].price:
                    price_str = f"₹{offers.listings[0].price.amount}"
                reviews_str = "No ratings"
                if customer_reviews:
                    rating_count = customer_reviews.count or 0
                    stars_score = customer_reviews.stars_score or "N/A"
                    reviews_str = f"{stars_score} ({rating_count} reviews)" if rating_count > 0 else "No ratings"
                products.append({
                    "site": "Amazon",
                    "name": item_info.title.display_value if item_info and item_info.title else "Unknown Product",
                    "brand": brand_name,
                    "price": price_str,
                    "reviews": reviews_str,
                    "match_score": "90%",
                    "relevance_note": "High relevance from Amazon PA API",
                    "inferred_color": "N/A",
                    "inferred_style": "N/A",
                    "link": item.detail_page_url if item else "#",
                    "is_best_match": False
                })
        logger.info(f"Found {len(products)} products from Amazon PA API.", extra={"reqid": request_id})
        return products
    except asyncio.TimeoutError:
        logger.error(f"Amazon PA API call timed out.", extra={"reqid": request_id})
        return []
    except Exception as e:
        logger.error(f"Amazon PA API error: {e}", exc_info=True, extra={"reqid": request_id})
        return []

# -------------------------
# Web Scraping with SerpAPI
# -------------------------
async def fetch_page(url: str, request_id: str, use_playwright: bool = False) -> str:
    start_time = time.time()
    try:
        if use_playwright:
            async with async_playwright() as playwright:
                browser = await playwright.chromium.launch(
                    headless=True,
                    args=['--no-sandbox', '--disable-setuid-sandbox', '--disable-dev-shm-usage'],
                    timeout=int(CONFIG["SCRAPE_TIMEOUT"] * 1000)
                )
                page = await browser.new_page()
                await page.goto(url, timeout=int(CONFIG["SCRAPE_TIMEOUT"] * 1000), wait_until="domcontentloaded")
                content = await page.content()
                await browser.close()
                logger.debug(f"Playwright fetched {url} in {time.time() - start_time:.2f}s", extra={"reqid": request_id})
                return content
        else:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=CONFIG["SCRAPE_TIMEOUT"])) as session:
                async with session.get(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/100.0.4896.88 Safari/537.36"}) as resp:
                    resp.raise_for_status()
                    logger.debug(f"aiohttp fetched {url} ({resp.status}) in {time.time() - start_time:.2f}s", extra={"reqid": request_id})
                    return await resp.text()
    except aiohttp.ClientError as e:
        logger.error(f"aiohttp ClientError for {url}: {e}", extra={"reqid": request_id})
        return ""
    except Exception as e:
        logger.error(f"Fetch error for {url}: {e}", exc_info=True, extra={"reqid": request_id})
        return ""

async def parse_product_data(html_content: str, site_name: str, url: str, request_id: str) -> Dict[str, Any]:
    try:
        try:
            soup = BeautifulSoup(html_content, 'lxml')
        except Exception:
            soup = BeautifulSoup(html_content, 'html.parser')
        selectors = SITE_SELECTORS.get(site_name.lower(), SITE_SELECTORS["unknown"])
        def find_first(sels_list):
            for s in sels_list:
                e = soup.select_one(s)
                if e:
                    return e
            return None
        name_elem = find_first(selectors.get("name", []))
        name = name_elem.text.strip() if name_elem else "Unknown Product"
        brand_elem = find_first(selectors.get("brand", []))
        brand = brand_elem.text.strip() if brand_elem else "Unknown Brand"
        price_elem = find_first(selectors.get("price", []))
        price = price_elem.text.strip() if price_elem else "N/A"
        price = re.sub(r'[^\d₹.,]', '', price)
        price = price.replace(',', '')
        price_match = re.search(r'₹\s*([\d.]+)', price) or re.search(r'INR\s*([\d.]+)', price, re.IGNORECASE)
        if price_match:
            price = f"₹{float(price_match.group(1)):.2f}"
        elif price != "N/A" and not price.startswith("₹"):
            try:
                price = f"₹{float(price):.2f}"
            except ValueError:
                pass
        reviews_elem = find_first(selectors.get("reviews", []))
        reviews = reviews_elem.text.strip() if reviews_elem else "No reviews"
        reviews = re.sub(r'\s+', ' ', reviews).strip()
        rating_elem = find_first(selectors.get("rating", []))
        rating = rating_elem.text.strip() if rating_elem else "N/A"
        rating = re.sub(r'[^\d.]', '', rating).strip()
        product_data = {
            "name": name,
            "brand": brand,
            "price": price,
            "reviews": reviews,
            "rating": rating,
            "site": site_name,
            "link": url,
            "match_score": "85%",
            "relevance_note": f"Product from {site_name}",
            "inferred_color": "N/A",
            "inferred_style": "N/A",
            "is_best_match": False
        }
        logger.debug(f"Parsed product from {site_name}: {name}", extra={"reqid": request_id})
        return product_data
    except Exception as e:
        logger.error(f"Parsing error for {site_name} from URL {url}: {e}", exc_info=True, extra={"reqid": request_id})
        return {}

async def search_ecommerce_sites(description: str, request_id: str) -> List[Dict[str, Any]]:
    """
    Uses SerpAPI to search Google Shopping for products from major e-commerce sites.
    Then scrapes product details from those sites using Playwright.
    Also combines with Flipkart and Amazon API data if available.
    """
    all_products: List[Dict[str, Any]] = []
    
    if not CONFIG["SERPAPI_KEY"]:
        logger.warning("SERPAPI_KEY missing. Using simulated search with Gemini enhancement as fallback.", extra={"reqid": request_id})
        return await simulate_search_with_gemini_enhancement(description, request_id)
    
    try:
        cleaned_description = await clean_description(description, request_id)
        style_info = await extract_keywords(cleaned_description, request_id)
        
        # SerpAPI Google Shopping Search
        search_query_serpapi = f"{cleaned_description} fashion india"
        params_serpapi = {
            "q": search_query_serpapi,
            "api_key": CONFIG["SERPAPI_KEY"],
            "num": 20,
            "tbm": "shop",
            "gl": "in",
            "hl": "en",
            "location": "India",
        }
        
        def sync_serpapi_search():
            client = serpapi.Client()
            return client.search(params_serpapi)
        
        serpapi_results = await asyncio.get_event_loop().run_in_executor(EXECUTOR, sync_serpapi_search)
        
        # Extract product URLs from SerpAPI results
        serpapi_product_urls = []
        for r in serpapi_results.get("shopping_results", []) + serpapi_results.get("organic_results", [])[:15]:
            url = r.get("link")
            if url and any(s.lower() in url.lower() for s in SITES):
                serpapi_product_urls.append({"url": url, "source": "SerpAPI"})
        
        logger.info(f"SerpAPI found {len(serpapi_product_urls)} product URLs from e-commerce sites", extra={"reqid": request_id})
        
        # Concurrently fetch and parse scraped product data
        sem = asyncio.Semaphore(CONFIG["MAX_CONCURRENT_REQUESTS"])
        
        async def fetch_and_parse_single_url(item: Dict[str, str]):
            url = item["url"]
            site = next((s for s in SITES if s.lower() in url.lower()), "Unknown")
            async with sem:
                html = await fetch_page(url, request_id, use_playwright=True)
                if html:
                    product_data = await parse_product_data(html, site, url, request_id)
                    return product_data
                return {}
        
        scraping_tasks = [fetch_and_parse_single_url(item) for item in serpapi_product_urls[:min(len(serpapi_product_urls), 7)]]
        scraped_products = await asyncio.gather(*scraping_tasks, return_exceptions=True)
        scraped_products = [p for p in scraped_products if isinstance(p, dict) and p.get("name") not in ["Unknown Product", "Unknown"]]
        all_products.extend(scraped_products)
        
        # Run Flipkart & Amazon API calls concurrently
        flipkart_task = asyncio.create_task(search_flipkart_affiliate(cleaned_description, request_id))
        amazon_task = asyncio.create_task(search_amazon_pa_api(cleaned_description, request_id))
        
        api_products = await asyncio.gather(flipkart_task, amazon_task, return_exceptions=True)
        for res in api_products:
            if isinstance(res, list):
                all_products.extend(res)
            elif isinstance(res, Exception):
                logger.error(f"Error in external API call: {res}", exc_info=True, extra={"reqid": request_id})
        
        # Deduplicate products based on link
        seen_links = set()
        unique_products = []
        for p in all_products:
            if p["link"] not in seen_links and p.get("name") not in ["Unknown Product", "Unknown"] and p.get("price") != "N/A":
                seen_links.add(p["link"])
                unique_products.append(p)
        
        # Gemini Enhancement: Infer color and style, and refine relevance notes
        async def enhance_product_details(p_item: Dict[str, Any]):
            try:
                prompt = (
                    f"Given the fashion query '{truncate_prompt(cleaned_description, 500)}' "
                    f"and this product name '{p_item['name']}' from '{p_item['site']}', "
                    f"infer the most likely primary color and general style for the Indian market. "
                    f"Also, write a very brief, engaging relevance note (1-2 sentences) explaining "
                    f"why this product matches the original query, focusing on style, color, or occasion. "
                    f"Output as JSON: {{'inferred_color': 'str', 'inferred_style': 'str', 'relevance_note': 'str'}}. "
                    f"If uncertain, use 'multi-color'/'various' for color and 'versatile' for style."
                )
                response = await run_in_threadpool(
                    lambda: text_model.generate_content(prompt, safety_settings={'HARM_CATEGORY_DANGEROUS_CONTENT': 'BLOCK_NONE'}),
                    timeout=CONFIG["GENERATE_TIMEOUT"]
                )
                json_str = response.text.strip()
                if json_str.startswith("```json"):
                    json_str = json_str.split("```json")[1].split("```")[0].strip()
                elif json_str.startswith("```"):
                    json_str = json_str.split("```")[1].strip()
                
                inferred_details = json.loads(json_str)
                p_item["inferred_color"] = inferred_details.get("inferred_color", style_info.get("colors", ["N/A"])[0])
                p_item["inferred_style"] = inferred_details.get("inferred_style", style_info.get("style", "N/A"))
                p_item["relevance_note"] = inferred_details.get("relevance_note", p_item.get("relevance_note", "Good match."))
            except Exception as e:
                logger.warning(f"Gemini product detail enhancement failed for {p_item.get('name')}: {e}", extra={"reqid": request_id})
                p_item["inferred_color"] = p_item.get("inferred_color", style_info.get("colors", ["N/A"])[0])
                p_item["inferred_style"] = p_item.get("inferred_style", style_info.get("style", "N/A"))
        
        enhance_tasks = [enhance_product_details(p) for p in unique_products]
        await asyncio.gather(*enhance_tasks)
        
        # Gemini Ranking: Use LLM to rank the final set of unique products
        if unique_products:
            product_summaries = [f"{i+1}. {p['name']} by {p['brand']} ({p['site']}) at {p['price']}. Details: {p['inferred_color']} {p['inferred_style']}." for i, p in enumerate(unique_products)]
            rank_prompt = (
                f"I'm looking for fashion items based on '{truncate_prompt(cleaned_description, 500)}' for the Indian market. "
                f"Here are some product candidates:\n{'\n'.join(product_summaries)}\n\n"
                f"Rank these products from most to least relevant (1-100 score). "
                f"Output a JSON list of objects, each with 'original_index' (0-based) and 'score'. "
                f"Example: [{{'original_index': 0, 'score': 95}}, {{'original_index': 1, 'score': 88}}]. "
                f"Do not include any other text."
            )
            try:
                response = await run_in_threadpool(
                    lambda: text_model.generate_content(rank_prompt, safety_settings={'HARM_CATEGORY_DANGEROUS_CONTENT': 'BLOCK_NONE'}),
                    timeout=CONFIG["GENERATE_TIMEOUT"]
                )
                rank_json_str = response.text.strip()
                if rank_json_str.startswith("```json"):
                    rank_json_str = rank_json_str.split("```json")[1].split("```")[0].strip()
                elif rank_json_str.startswith("```"):
                    rank_json_str = rank_json_str.split("```")[1].strip()
                
                ranked_scores = json.loads(rank_json_str)
                for rank_item in ranked_scores:
                    idx = rank_item.get("original_index")
                    score = rank_item.get("score")
                    if idx is not None and 0 <= idx < len(unique_products) and isinstance(score, (int, float)):
                        unique_products[idx]["match_score"] = f"{min(100, max(0, int(score)))}%"
            except Exception as e:
                logger.warning(f"Gemini ranking failed: {e}. Using default scores.", extra={"reqid": request_id})
                pass
        
        # Sort by match score and mark the best match
        if unique_products:
            unique_products.sort(key=lambda x: int(x["match_score"][:-1]) if x["match_score"] != "N/A" else 0, reverse=True)
            if unique_products:
                unique_products[0]["is_best_match"] = True
        
        logger.info(f"Returning {len(unique_products)} unique products after SerpAPI search and enhancement.", extra={"reqid": request_id})
        return unique_products
    
    except asyncio.TimeoutError:
        logger.error(f"Search operation timed out after {CONFIG['SEARCH_TIMEOUT']}s. Falling back to simulation.", extra={"reqid": request_id})
        return await simulate_search_with_gemini_enhancement(description, request_id)
    except Exception as e:
        logger.error(f"Overall search failed: {e}", exc_info=True, extra={"reqid": request_id})
        return await simulate_search_with_gemini_enhancement(description, request_id)

async def simulate_search_with_gemini_enhancement(description: str, request_id: str) -> List[Dict[str, Any]]:
    cleaned = await clean_description(description, request_id)
    style_info = await extract_keywords(cleaned, request_id)
    style = style_info.get("style", "general")
    colors = style_info.get("colors", [])
    occasion = style_info.get("occasion", "any")
    await asyncio.sleep(CONFIG["SIMULATED_SEARCH_LATENCY"])
    num_products = random.randint(4, 7)
    applicable_brands = []
    if occasion != "any" and occasion.lower() in BRAND_POOLS:
        applicable_brands = BRAND_POOLS[occasion.lower()]
    elif style != "general" and style.lower() in BRAND_POOLS:
        applicable_brands = BRAND_POOLS[style.lower()]
    else:
        applicable_brands = BRAND_POOLS["general"]
    products = []
    base_price = 1000 + (2000 if style in ["formal", "wedding", "elegant", "saree", "lehenga"] else 0)
    for i in range(num_products):
        site = random.choice(SITES)
        brand = random.choice(applicable_brands)
        price_val = random.uniform(base_price, base_price + 5000)
        price = f"₹{price_val:.2f}"
        rating_val = random.uniform(3.8, 5.0)
        review_count_val = random.randint(50, 5000)
        reviews = f"{rating_val:.1f} ({review_count_val} reviews)"
        match_score = min(99, 70 + (10 if style != "general" else 0) + (5 if colors else 0) + (5 if occasion != "any" else 0) + random.randint(-5, 10))
        inferred_color = colors[0] if colors else random.choice(["neutral", "blue", "black", "pink", "green", "red"])
        inferred_style = style if style != "general" else random.choice(["casual", "formal", "chic", "ethnic", "modern"])
        inferred_occasion = occasion if occasion != "any" else "versatile"
        try:
            name_prompt = (
                f"Generate a realistic product name for an Indian fashion item matching the description: "
                f"'{cleaned}' with inferred color '{inferred_color}', style '{inferred_style}', "
                f"and occasion '{inferred_occasion}'. Keep it concise and brand-appropriate (e.g., '{brand}'). "
                f"Example: 'Manyavar Silk Blend Kurta Set', 'ZARA Floral Print Maxi Dress'."
            )
            name_response = await run_in_threadpool(
                lambda: text_model.generate_content(name_prompt, safety_settings={'HARM_CATEGORY_DANGEROUS_CONTENT': 'BLOCK_NONE'}),
                timeout=CONFIG["GENERATE_TIMEOUT"] / 2
            )
            product_name = name_response.text.strip()
        except Exception as e:
            logger.warning(f"Simulated product name generation failed: {e}", extra={"reqid": request_id})
            product_name = f"{inferred_color.title()} {inferred_style.title()} {'Outfit' if style=='general' else style.title()} by {brand}"
        safe_desc = re.sub(r'[^a-zA-Z0-9_\-]', '_', cleaned.replace(' ', '_'))
        products.append({
            "site": site,
            "name": product_name,
            "brand": brand,
            "price": price,
            "reviews": reviews,
            "match_score": f"{match_score}%",
            "relevance_note": f"Great for {inferred_occasion}, featuring {inferred_color} in {inferred_style} style.",
            "inferred_color": inferred_color,
            "inferred_style": inferred_style,
            "link": f"https://example.com/{site.lower()}/product_{safe_desc}_{i}",
            "is_best_match": False
        })
    products.sort(key=lambda x: int(x["match_score"][:-1]), reverse=True)
    if products:
        products[0]["is_best_match"] = True
    logger.info(f"Returning {len(products)} simulated products.", extra={"reqid": request_id})
    return products

# -------------------------
# Caching
# -------------------------
async def get_cached_or_compute(key: str, compute_fn, ttl: int, request_id: str):
    try:
        if redis:
            val = await redis.get(key)
            if val:
                logger.debug(f"Cache HIT for key: {key}", extra={"reqid": request_id})
                return json.loads(val)
            logger.debug(f"Cache MISS for key: {key}. Computing...", extra={"reqid": request_id})
            result = await compute_fn()
            await redis.setex(key, ttl, json.dumps(result, ensure_ascii=False))
            return result
        else:
            v = await cache.get(key)
            if v is not None:
                logger.debug(f"In-memory Cache HIT for key: {key}", extra={"reqid": request_id})
                return v
            logger.debug(f"In-memory Cache MISS for key: {key}. Computing...", extra={"reqid": request_id})
            result = await compute_fn()
            await cache.set(key, result, ttl=ttl)
            return result
    except Exception as e:
        logger.error(f"Cache operation error for key {key}: {e}. Computing directly.", exc_info=True, extra={"reqid": request_id})
        return await compute_fn()

# -------------------------
# HTML Table
# -------------------------
def format_comparison_table(products: List[Dict[str, Any]]) -> str:
    if not products:
        return "<p>No specific product recommendations found at the moment. Try refining your query, for example, 'blue office shirt for men'.</p>"
    headers = ["Site", "Product Name", "Brand", "Price (INR)", "Reviews", "Rating", "Match", "Details", "Link"]
    header_row = "".join([f'<th style="padding:10px;border:1px solid #ddd;background:#e0f2f7;text-align:left;font-weight:600;color:#006064;">{h}</th>' for h in headers])
    rows = []
    for p in products:
        style_attr = 'style="font-weight:bold;background:#e8f5e8;color:#1b5e20;"' if p.get("is_best_match") else 'style="color:var(--color-text);"'
        link = html.escape(p.get("link", "#"), quote=True)
        if not link.startswith(('http://', 'https://')):
            link = "#"
        row = (
            f'<tr {style_attr}>'
            f'<td style="padding:8px;border:1px solid #ddd;">{html.escape(p.get("site", "N/A"))}</td>'
            f'<td style="padding:8px;border:1px solid #ddd;">{html.escape(p.get("name", "N/A"))}</td>'
            f'<td style="padding:8px;border:1px solid #ddd;">{html.escape(p.get("brand", "N/A"))}</td>'
            f'<td style="padding:8px;border:1px solid #ddd;">{html.escape(p.get("price", "N/A"))}</td>'
            f'<td style="padding:8px;border:1px solid #ddd;">{html.escape(p.get("reviews", "N/A"))}</td>'
            f'<td style="padding:8px;border:1px solid #ddd;">{html.escape(p.get("rating", "N/A"))}</td>'
            f'<td style="padding:8px;border:1px solid #ddd;font-weight:bold;">{html.escape(p.get("match_score", "N/A"))}</td>'
            f'<td style="padding:8px;border:1px solid #ddd;">{html.escape(p.get("inferred_color", "N/A"))}/{html.escape(p.get("inferred_style", "N/A"))}</td>'
            f'<td style="padding:8px;border:1px solid #ddd;"><a href="{link}" target="_blank" rel="noopener noreferrer" style="color:var(--color-primary-dark);text-decoration:none;font-weight:500;">View Product</a></td>'
            '</tr>'
        )
        rows.append(row)
    table_style = 'width:100%;border-collapse:collapse;margin-top:15px;font-size:0.9em;table-layout:fixed;'
    caption = f"<caption style='caption-side:top;text-align:left;font-size:1.1em;font-weight:600;margin-bottom:10px;color:#4a148c;'>Top Product Matches</caption>"
    table = f"<div style='overflow-x:auto;'><table style='{table_style}'>{caption}<thead><tr>{header_row}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
    return f"{table}"

# -------------------------
# Endpoints
# -------------------------
@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.get("/health")
async def health():
    return JSONResponse({
        "status": "ok",
        "env": CONFIG["ENV"],
        "cache_ttl": CONFIG["CACHE_TTL"],
        "cache": "redis" if redis else "memory",
        "gemini_model": CONFIG["GEMINI_MODEL_NAME"],
        "serpapi_configured": bool(CONFIG["SERPAPI_KEY"]),
        "flipkart_api_configured": bool(CONFIG["FLIPKART_AFFILIATE_ID"]),
        "amazon_pa_api_configured": bool(CONFIG["AMAZON_ACCESS_KEY"]),
    })

@app.post("/clear-cache")
async def clear_cache(request: Request):
    reqid = request.state.reqid
    if CONFIG["ENV"] == "production":
        if request.headers.get("X-CACHE-KEY") != CONFIG["CACHE_CLEAR_KEY"]:
            raise HTTPException(status_code=403, detail="Forbidden: Invalid cache clear key")
    if redis:
        await redis.flushdb()
        logger.info("Redis cache flushed.", extra={"reqid": reqid})
    else:
        await cache.clear()
        logger.info("In-memory cache cleared.", extra={"reqid": reqid})
    return {"message": "Cache cleared successfully."}

@app.post("/api/chat", response_model=ChatResponse)
async def chat(req: ChatRequest, request: Request):
    reqid = request.state.reqid
    msg = req.message
    logger.info(f"User message received: {msg[:100]}...", extra={"reqid": reqid})
    
    if limiter:
        await limiter.limit(CONFIG["RATE_LIMIT"])(request, request.state.reqid)
    else:
        if not await simple_rate_limit(request.client.host):
            raise HTTPException(status_code=429, detail="Too many requests. Please try again in a moment.")
    
    safe_msg = truncate_prompt(msg, CONFIG["MAX_INPUT_LENGTH"])
    msg_hash = hashlib.sha256(safe_msg.encode()).hexdigest()
    model_suffix = CONFIG["GEMINI_MODEL_NAME"].replace("-", "_")
    
    text_key = f"fashion_text_v2:{model_suffix}:{msg_hash}"
    img_key = f"fashion_img_v2:{model_suffix}:{msg_hash}"
    search_key = f"fashion_search_v2:{model_suffix}:{msg_hash}"
    
    text_task = asyncio.create_task(get_cached_or_compute(text_key, lambda: generate_text_response_with_gemini(safe_msg, reqid), CONFIG["CACHE_TTL"], reqid))
    img_task = asyncio.create_task(get_cached_or_compute(img_key, lambda: generate_image_with_gemini(safe_msg, reqid), CONFIG["CACHE_TTL"], reqid))
    search_task = asyncio.create_task(get_cached_or_compute(search_key, lambda: search_ecommerce_sites(safe_msg, reqid), CONFIG["CACHE_TTL"], reqid))
    
    try:
        overall_timeout = max(CONFIG["GENERATE_TIMEOUT"] * 2, CONFIG["SEARCH_TIMEOUT"] + CONFIG["GENERATE_TIMEOUT"])
        done, pending = await asyncio.wait(
            [text_task, img_task, search_task],
            timeout=overall_timeout,
            return_when=asyncio.ALL_COMPLETED
        )
        text_response = "I'm having a little trouble with the text response. Please try again."
        image_url = "https://picsum.photos/seed/error/500/400"
        products = []
        for task in done:
            if task is text_task:
                if not task.exception():
                    text_response = task.result()
                else:
                    logger.error(f"Text generation task failed: {task.exception()}", exc_info=True, extra={"reqid": reqid})
            elif task is img_task:
                if not task.exception():
                    image_url = task.result()
                else:
                    logger.error(f"Image prompt generation task failed: {task.exception()}", exc_info=True, extra={"reqid": reqid})
            elif task is search_task:
                if not task.exception():
                    products = task.result()
                else:
                    logger.error(f"Search task failed: {task.exception()}", exc_info=True, extra={"reqid": reqid})
        for task in pending:
            task.cancel()
            logger.warning(f"Task '{task.get_name()}' was cancelled due to timeout.", extra={"reqid": reqid})
            try:
                await task
            except asyncio.CancelledError:
                pass
        if not done:
            logger.warning("All tasks timed out.", extra={"reqid": reqid})
    except Exception as e:
        logger.exception("An unexpected error occurred during chat processing", extra={"reqid": reqid})
        raise HTTPException(status_code=500, detail="An unexpected internal error occurred.")
    
    comparison_html = format_comparison_table(products)
    logger.info(f"Completed chat response for '{safe_msg[:50]}...'", extra={"reqid": reqid})
    return ChatResponse(
        text_response=str(text_response),
        image_url=str(image_url),
        comparison_table=comparison_html
    )