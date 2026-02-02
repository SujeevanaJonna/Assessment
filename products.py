"""
Product generation and knowledge base creation module.
Generates a catalog of 260+ realistic tech products.
"""

import random
from typing import List, Dict, Any


def generate_products(n: int = 260, seed: int = 42) -> List[Dict[str, Any]]:
    """Generate `n` product entries with name, price, features and warranty.

    Args:
        n: Number of products to generate
        seed: Random seed for reproducibility

    Returns:
        List of product dictionaries with keys: product, price, features, warranty
    """
    random.seed(seed)

    categories = [
        ("SmartWatch", ["Heart rate", "GPS", "Sleep tracking", "7-day battery", "Water resistant 50m", "NFC"]),
        ("Earbuds", ["ANC", "24-hour battery", "Bluetooth 5.2", "Wireless charging", "IPX5"]),
        ("Power Bank", ["Fast charging 22.5W", "USB-C & USB-A", "20000mAh", "LED display"]),
        ("Speaker", ["Bluetooth 5.2", "Water resistant", "12-hour battery", "Stereo sound"]),
        ("Charger", ["65W", "USB-C PPS", "GaN", "Compact"]),
        ("Cable", ["USB-C to USB-C", "2m", "Braided", "Fast charge"]),
        ("Headphones", ["ANC", "40-hour battery", "Comfort-fit", "Bluetooth 5.3"]),
        ("Fitness Band", ["Heart rate", "SpO2", "14-day battery", "Sleep tracking"]),
        ("Tablet", ["10.4 inch", "Wi-Fi", "64GB", "8000mAh battery"]),
        ("Smartphone", ["6.5 inch", "128GB", "Triple camera", "5000mAh"]),
    ]

    adjectives = ["Pro", "X", "Plus", "Lite", "Max", "Elite", "Ultra", "Neo", "One", "Go"]
    brands = ["TechGear", "NovaTek", "PulseBee", "AeroSound", "Voltix", "Zenith", "Orbit"]

    products = []
    for i in range(n):
        cat, feats = random.choice(categories)
        brand = random.choice(brands)
        adj = random.choice(adjectives)
        model_num = random.randint(1, 999)

        # Compose a name
        name = f"{brand} {cat} {adj} {model_num}"

        # Price ranges by category
        if "SmartWatch" in cat or "Smartphone" in cat or "Tablet" in cat:
            price = random.randint(2999, 49999)
        elif "Earbuds" in cat or "Headphones" in cat or "Speaker" in cat:
            price = random.randint(999, 12999)
        elif "Power Bank" in cat or "Charger" in cat or "Cable" in cat:
            price = random.randint(299, 4999)
        else:
            price = random.randint(499, 19999)

        # Pick 2-4 features
        features = random.sample(feats, k=min(len(feats), random.randint(2, 4)))

        # Warranty: mostly 1 year, some have extended
        warranty = "1 year standard"
        if random.random() < 0.05:
            warranty += ", 2 years extended (₹1,999)"

        product = {
            "product": name,
            "price": f"₹{price}",
            "features": ", ".join(features),
            "warranty": warranty,
        }
        products.append(product)

    return products


def build_knowledge_base(products: List[Dict[str, Any]]) -> str:
    """Convert product list into a formatted knowledge base text.

    Args:
        products: List of product dictionaries

    Returns:
        Formatted knowledge base string
    """
    # Start with global policies for better retrieval
    lines = []
    lines.append("="*50)
    lines.append("TECHGEAR SUPPORT POLICIES")
    lines.append("="*50)
    lines.append("")
    
    lines.append("RETURN POLICY:")
    lines.append("TechGear offers a 7-day no-questions-asked return policy.")
    lines.append("If you're not satisfied with your purchase, you can return it within 7 days for a full refund.")
    lines.append("Refunds are processed and credited back to your original payment method within 5-7 business days.")
    lines.append("All returned items must be in original condition with original packaging.")
    lines.append("")
    
    lines.append("WARRANTY INFORMATION:")
    lines.append("All TechGear products come with at least 1 year standard warranty covering manufacturing defects.")
    lines.append("Extended warranty options (2 years) are available for ₹1,999 on selected products.")
    lines.append("Warranty covers hardware defects but excludes accidental damage, liquid damage, or misuse.")
    lines.append("To claim warranty, contact support@techgear.com with proof of purchase and photos of the issue.")
    lines.append("")
    
    lines.append("CUSTOMER SUPPORT:")
    lines.append("TechGear support is available Monday to Saturday, 9AM to 6PM IST.")
    lines.append("You can reach us at: support@techgear.com")
    lines.append("All inquiries are answered within 24 business hours.")
    lines.append("")
    lines.append("="*50)
    lines.append("PRODUCT CATALOG")
    lines.append("="*50)
    lines.append("")
    
    # Add products
    for p in products:
        lines.append(f"Product: {p['product']}")
        lines.append(f"Price: {p['price']} | Features: {p['features']}")
        lines.append(f"Warranty: {p['warranty']}")
        lines.append("")

    return "\n".join(lines)
