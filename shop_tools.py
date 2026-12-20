# shop_tools.py

PRODUCTS = {
    "samsung": {"price": 25000, "stock": 12},
    "iphone": {"price": 90000, "stock": 0},
    "xiaomi": {"price": 18000, "stock": 5},
}

DELIVERY_INFO = {
    "dhaka": {"cost": 60, "days": "1"},
    "chattogram": {"cost": 120, "days": "2-3"},
    "rajshahi": {"cost": 120, "days": "2-3"},
    "khulna": {"cost": 130, "days": "2-3"},
    "barishal": {"cost": 120, "days": "2-3"},
    "sylhet": {"cost": 120, "days": "2-3"},
    "rangpur": {"cost": 150, "days": "3-4"},
    "mymensingh": {"cost": 100, "days": "1-2"},
    "other": {"cost": 150, "days": "3-5"},
}

# ✅ NEW: the ONLY discounts that exist. The AI cannot invent one.
COUPONS = {"WELCOME5": 5, "EID10": 10}


def find_product(name: str):
    """Return (brand, product) or (None, None)."""
    name = name.lower().strip()
    for brand, product in PRODUCTS.items():
        if brand in name:
            return brand, product
    return None, None


def get_delivery_info(city: str) -> dict:
    """Get the delivery cost (Taka) and estimated days for a city.

    Args:
        city: The city name, for example "Dhaka" or "Sylhet".
    """
    info = DELIVERY_INFO.get(city.lower().strip())
    if info is not None:
        return {"found": True, "cost": info["cost"], "days": info["days"]}
    other = DELIVERY_INFO["other"]
    return {
        "found": False,
        "message": f"'{city}' is not a main city. Standard rate is used.",
        "cost": other["cost"],
        "days": other["days"],
    }


def get_product_price(product_name: str) -> dict:
    """Get the price (Taka) and stock count of a phone.

    Args:
        product_name: The brand only, like "samsung", "iphone" or "xiaomi".
    """
    brand, product = find_product(product_name)
    if product is None:
        return {"found": False, "message": f"No product found with name '{product_name}'."}
    return {"found": True, "brand": brand,
            "price": product["price"], "stock": product["stock"]}


def check_order(product_name: str, quantity: int) -> dict:
    """(Helper for create_quote. Not given to the AI any more.)"""
    if quantity <= 0:
        return {"ok": False, "reason": "Quantity must be at least 1."}

    brand, product = find_product(product_name)
    if product is None:
        return {"ok": False, "reason": f"No product found with name '{product_name}'."}

    stock = product["stock"]
    if stock == 0:
        return {"ok": False, "reason": "Sorry, this product is currently out of stock."}
    if quantity > stock:
        return {"ok": False, "reason": f"Only {stock} units are available in stock."}
    return {"ok": True}


# ✅ NEW: ONE tool does the whole quote. All rules are in CODE.
def create_quote(product_name: str, quantity: int,
                 city: str = "", coupon_code: str = "") -> dict:
    """Create a price quote: checks stock, adds delivery, applies a coupon, and
    calculates the final total.

    Args:
        product_name: The brand only, like "samsung", "iphone" or "xiaomi".
        quantity: How many phones the customer wants.
        city: The delivery city. Leave empty if the customer did not say a city.
        coupon_code: A coupon code ONLY if the customer typed one. Leave empty
            if there is none. Never make up a code.
    """
    check = check_order(product_name, quantity)
    if not check["ok"]:
        return {"ok": False, "reason": check["reason"]}

    brand, product = find_product(product_name)

    delivery_cost = 0
    delivery_days = None
    delivery_note = ""
    if city.strip():
        d = get_delivery_info(city)
        delivery_cost = d["cost"]
        delivery_days = d["days"]
        if not d["found"]:
            delivery_note = "This is a standard estimate (city is not in the main list)."

    discount_percent = 0
    code = ""
    if coupon_code.strip():
        code = coupon_code.strip().upper()
        if code not in COUPONS:
            return {"ok": False, "reason": f"The coupon code '{coupon_code}' is not valid."}
        discount_percent = COUPONS[code]

    subtotal = product["price"] * quantity
    discount_amount = subtotal * discount_percent / 100
    final_total = subtotal - discount_amount + delivery_cost

    return {
        "ok": True,
        "brand": brand,
        "unit_price": product["price"],
        "quantity": quantity,
        "subtotal": subtotal,
        "coupon": code or None,
        "discount_percent": discount_percent,
        "discount_amount": discount_amount,
        "delivery_city": city.strip() or None,
        "delivery_cost": delivery_cost,
        "delivery_days": delivery_days,
        "delivery_note": delivery_note,
        "final_total": final_total,
    }


# ❌ REMOVED: calculate_total_price (it accepted ANY price and ANY discount from the AI)