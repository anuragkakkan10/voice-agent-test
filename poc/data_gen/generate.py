"""Seeds the mock enterprise datastore layer with synthetic Wings-style
FMCG data: run once against the docker-compose'd Postgres before starting
the four services (or the wings_agent) against it.

    cd poc
    docker compose up -d postgres
    pip install -r data_gen/requirements.txt
    python data_gen/generate.py

Product/brand names are invented, not real Wings SKUs - this is synthetic
data standing in for an enterprise catalog we don't have access to, not a
scrape of anyone's real product line.

Deliberately not uniform: shop order frequency and basket size follow a
power-law-ish distribution (a few high-frequency shops, a long tail of
occasional ones), because a flat/uniform synthetic customer base hides
exactly the cache-hit-rate and long-tail-latency effects a real deployment
would have.
"""
from __future__ import annotations

import datetime
import os
import random

import psycopg
from sentence_transformers import SentenceTransformer

random.seed(42)

DSN = os.environ.get("DATABASE_URL", "postgresql://postgres:postgres@localhost:5433/wings_poc")
REGIONS = ["Jakarta", "Surabaya", "Medan", "Makassar"]
NUM_SHOPS = 2000
CURRENCY = "IDR"

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;

DROP TABLE IF EXISTS product_docs, order_items, orders, shops, promotions,
    inventory, price_tiers, products CASCADE;

CREATE TABLE products (
    sku TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    category TEXT NOT NULL,
    product_line TEXT NOT NULL,
    base_unit_price NUMERIC(12,2) NOT NULL,
    currency TEXT NOT NULL DEFAULT 'IDR'
);

CREATE TABLE price_tiers (
    sku TEXT NOT NULL REFERENCES products(sku),
    min_qty INT NOT NULL,
    unit_price NUMERIC(12,2) NOT NULL,
    PRIMARY KEY (sku, min_qty)
);

CREATE TABLE promotions (
    sku TEXT NOT NULL REFERENCES products(sku),
    label TEXT NOT NULL,
    discount_pct NUMERIC(5,2) NOT NULL,
    active_until DATE NOT NULL
);

CREATE TABLE inventory (
    sku TEXT NOT NULL REFERENCES products(sku),
    region TEXT NOT NULL,
    quantity_available INT NOT NULL,
    PRIMARY KEY (sku, region)
);

CREATE TABLE shops (
    shop_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    region TEXT NOT NULL,
    credit_limit NUMERIC(14,2) NOT NULL,
    upsell_opt_out BOOLEAN NOT NULL DEFAULT FALSE
);

CREATE TABLE orders (
    order_id SERIAL PRIMARY KEY,
    shop_id TEXT NOT NULL REFERENCES shops(shop_id),
    placed_at TIMESTAMPTZ NOT NULL
);

CREATE TABLE order_items (
    order_id INT NOT NULL REFERENCES orders(order_id),
    sku TEXT NOT NULL REFERENCES products(sku),
    quantity INT NOT NULL
);

-- No FK on sku: a doc often covers a whole product line (several SKUs/
-- variants), not one specific one.
CREATE TABLE product_docs (
    id SERIAL PRIMARY KEY,
    sku TEXT,
    title TEXT NOT NULL,
    chunk TEXT NOT NULL,
    embedding VECTOR(384)
);

CREATE INDEX product_docs_embedding_idx ON product_docs
    USING ivfflat (embedding vector_cosine_ops) WITH (lists = 10);
"""

# Each line expands into several SKUs (size/pack variants). Prices are
# per-unit at the smallest pack size; larger packs get a modest per-unit
# discount baked into the variant price itself (independent of the
# volume-tier discounts added later on top).
PRODUCT_LINES = [
    dict(
        name="Bersih Detergent Powder", category="home_care",
        variants=[("70g sachet", 2500), ("800g pouch", 18000), ("1.8kg pouch", 36000)],
        spec_text=(
            "Bersih Detergent Powder is a concentrated laundry powder formulated for "
            "hand-washing in hard water, common across Indonesian households. Removes "
            "oil and food stains at cold-water temperatures and rinses with less residue "
            "than standard powders. Available in single-wash sachets for daily top-up "
            "purchases and larger pouches for weekly restocking."
        ),
    ),
    dict(
        name="Kinclong Dishwashing Liquid", category="home_care",
        variants=[("200ml bottle", 6000), ("800ml bottle", 19000), ("1.5L refill pouch", 32000)],
        spec_text=(
            "Kinclong Dishwashing Liquid cuts through cooking oil common in Indonesian "
            "frying (minyak goreng) with a lime-based active formula. The 1.5L refill "
            "pouch is priced per-ml to reward shops that stock the refill for their "
            "regular customers rather than repeat small-bottle purchases."
        ),
    ),
    dict(
        name="Segar Bar Soap", category="personal_care",
        variants=[("70g single bar", 2000), ("70g 4-pack", 7200), ("70g 12-pack carton", 20000)],
        spec_text=(
            "Segar Bar Soap is a everyday bathing soap in a milled bar format, sold "
            "individually or in multi-bar packs. The 12-pack carton is the standard unit "
            "warungs restock in, since single bars sell fastest and run out first."
        ),
    ),
    dict(
        name="Ceria Toothpaste", category="personal_care",
        variants=[("75g tube", 4500), ("190g tube", 9800), ("190g twin-pack", 18000)],
        spec_text=(
            "Ceria Toothpaste contains fluoride and a mild mint flavor suited to daily "
            "family use. The 190g tube is the best per-gram value and is the size most "
            "returning customers ask for by name once they've tried the smaller 75g tube."
        ),
    ),
    dict(
        name="Wangi Shampoo", category="personal_care",
        variants=[("10ml sachet", 500), ("170ml bottle", 14000), ("340ml bottle", 25000)],
        spec_text=(
            "Wangi Shampoo sachets are the single highest-turnover SKU in the personal "
            "care category for small warungs - sold individually per wash, restocked "
            "almost daily in high-traffic shops. Bottle sizes serve customers who buy "
            "less frequently but in bulk."
        ),
    ),
    dict(
        name="Selera Instant Noodles - Fried", category="food",
        variants=[("single pack", 2800), ("5-pack sleeve", 13000), ("carton of 40", 96000)],
        spec_text=(
            "Selera Instant Noodles (Fried/goreng variant) is a dry stir-fried instant "
            "noodle with a sweet-savory seasoning packet, one of the highest-volume SKUs "
            "in the food category. The carton of 40 is the standard warung restock unit; "
            "shops that sell out of it mid-week are a strong signal for a volume-tier "
            "upsell on the next order."
        ),
    ),
    dict(
        name="Selera Instant Noodles - Soto", category="food",
        variants=[("single pack", 2800), ("5-pack sleeve", 13000), ("carton of 40", 96000)],
        spec_text=(
            "Selera Instant Noodles (Soto variant) is a clear, herb-spiced broth noodle, "
            "the second most popular flavor in the Selera line after Fried. Frequently "
            "cross-purchased in the same order as the Fried variant by shops that stock "
            "both flavors to cover customer preference."
        ),
    ),
    dict(
        name="Bumbu Seasoning Powder", category="food",
        variants=[("single sachet", 1000), ("box of 24", 21000), ("box of 48", 40000)],
        spec_text=(
            "Bumbu Seasoning Powder is an all-purpose savory seasoning sold as single "
            "sachets or bulk boxes, commonly bought alongside instant noodles and "
            "cooking oil as part of a household staples basket."
        ),
    ),
    dict(
        name="Segarindo Fruit Drink", category="beverage",
        variants=[("200ml bottle", 3000), ("24-pack carton", 62000), ("48-pack carton", 118000)],
        spec_text=(
            "Segarindo Fruit Drink is a chilled fruit-flavored beverage sold as single "
            "bottles for immediate consumption or cartons for restocking a shop's "
            "refrigerator. Demand rises sharply during Ramadan for iftar purchases."
        ),
    ),
    dict(
        name="Susu Kental Manis Condensed Milk", category="beverage",
        variants=[("370g can", 12000), ("6-can tray", 68000), ("12-can carton", 130000)],
        spec_text=(
            "Susu Kental Manis is sweetened condensed milk in a can, used in coffee, tea, "
            "and desserts. The 12-can carton is priced to reward shops ordering ahead of "
            "the Ramadan/Lebaran demand spike rather than restocking week to week."
        ),
    ),
]

# Volume-tier discount curve applied on top of each variant's own price -
# same shape as the pen example from the design discussion: buy more,
# pay less per unit.
TIERS = [(5, 0.95), (10, 0.90), (20, 0.85)]


def slugify(text: str) -> str:
    return "".join(c if c.isalnum() else "-" for c in text.lower()).strip("-")


def build_products() -> list[dict]:
    products = []
    for line_idx, line in enumerate(PRODUCT_LINES):
        for variant_idx, (variant_label, price) in enumerate(line["variants"]):
            sku = f"WG-{line_idx + 1:02d}{variant_idx + 1}"
            products.append(
                {
                    "sku": sku,
                    "name": f"{line['name']} ({variant_label})",
                    "category": line["category"],
                    "product_line": line["name"],
                    "base_unit_price": price,
                }
            )
    return products


def seed_products(conn: psycopg.Connection, products: list[dict]) -> None:
    with conn.cursor() as cur:
        for p in products:
            cur.execute(
                "INSERT INTO products (sku, name, category, product_line, base_unit_price, currency) "
                "VALUES (%s, %s, %s, %s, %s, %s)",
                (p["sku"], p["name"], p["category"], p["product_line"], p["base_unit_price"], CURRENCY),
            )
            for min_qty, multiplier in TIERS:
                cur.execute(
                    "INSERT INTO price_tiers (sku, min_qty, unit_price) VALUES (%s, %s, %s)",
                    (p["sku"], min_qty, round(p["base_unit_price"] * multiplier, 2)),
                )
            for region in REGIONS:
                # A handful of SKU/region combos deliberately stocked out,
                # so "is this even in stock" is a real question the agent
                # has to ask, not something it can assume.
                qty = 0 if random.random() < 0.05 else random.randint(20, 2000)
                cur.execute(
                    "INSERT INTO inventory (sku, region, quantity_available) VALUES (%s, %s, %s)",
                    (p["sku"], region, qty),
                )
        # ~15% of SKUs get an active promotion.
        for p in products:
            if random.random() < 0.15:
                cur.execute(
                    "INSERT INTO promotions (sku, label, discount_pct, active_until) VALUES (%s, %s, %s, %s)",
                    (
                        p["sku"],
                        random.choice(["Ramadan Bundle", "End of Month Push", "New Stock Clearance"]),
                        random.choice([5, 8, 10, 12]),
                        datetime.date.today() + datetime.timedelta(days=random.randint(5, 30)),
                    ),
                )
    conn.commit()


def seed_shops_and_orders(conn: psycopg.Connection, products: list[dict]) -> None:
    skus = [p["sku"] for p in products]
    with conn.cursor() as cur:
        for i in range(NUM_SHOPS):
            shop_id = f"shop-{i:05d}"
            region = random.choice(REGIONS)
            # Power-law-ish order frequency: most shops order rarely, a
            # small tail orders very often - this is what makes a
            # "customer context" cache hit-rate a real thing to measure,
            # not a uniform coin flip.
            order_count = min(40, int(random.paretovariate(1.3)))
            credit_limit = round(random.uniform(2_000_000, 50_000_000), -3)
            opt_out = random.random() < 0.1

            cur.execute(
                "INSERT INTO shops (shop_id, name, region, credit_limit, upsell_opt_out) "
                "VALUES (%s, %s, %s, %s, %s)",
                (shop_id, f"Toko {region} #{i}", region, credit_limit, opt_out),
            )

            for _ in range(order_count):
                days_ago = random.randint(0, 180)
                placed_at = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=days_ago)
                cur.execute(
                    "INSERT INTO orders (shop_id, placed_at) VALUES (%s, %s) RETURNING order_id",
                    (shop_id, placed_at),
                )
                order_id = cur.fetchone()[0]
                for sku in random.sample(skus, k=random.randint(1, 5)):
                    cur.execute(
                        "INSERT INTO order_items (order_id, sku, quantity) VALUES (%s, %s, %s)",
                        (order_id, sku, random.randint(1, 30)),
                    )
    conn.commit()


def seed_product_docs(conn: psycopg.Connection, products: list[dict]) -> None:
    model = SentenceTransformer("all-MiniLM-L6-v2")
    line_to_skus: dict[str, list[str]] = {}
    for p in products:
        line_to_skus.setdefault(p["product_line"], []).append(p["sku"])

    with conn.cursor() as cur:
        for line in PRODUCT_LINES:
            text = line["spec_text"]
            embedding = model.encode(text).tolist()
            embedding_str = "[" + ",".join(f"{x:.6f}" for x in embedding) + "]"
            skus_for_line = line_to_skus.get(line["name"], [])
            cur.execute(
                "INSERT INTO product_docs (sku, title, chunk, embedding) VALUES (%s, %s, %s, %s::vector)",
                (",".join(skus_for_line), line["name"], text, embedding_str),
            )
    conn.commit()


def main() -> None:
    print(f"Connecting to {DSN} ...")
    with psycopg.connect(DSN, autocommit=False) as conn:
        print("Creating schema...")
        with conn.cursor() as cur:
            cur.execute(SCHEMA)
        conn.commit()

        products = build_products()
        print(f"Seeding {len(products)} SKUs across {len(PRODUCT_LINES)} product lines...")
        seed_products(conn, products)

        print(f"Seeding {NUM_SHOPS} shops with power-law order history...")
        seed_shops_and_orders(conn, products)

        print("Embedding and seeding product knowledge docs (downloads the "
              "MiniLM model on first run, ~90MB)...")
        seed_product_docs(conn, products)

    print("Done.")


if __name__ == "__main__":
    main()
