-- DuckDB Medallion Schema for Juice Stand MVP (Bogotá, COP)
-- Layers: raw -> silver -> gold

CREATE SCHEMA IF NOT EXISTS raw;
CREATE SCHEMA IF NOT EXISTS silver;
CREATE SCHEMA IF NOT EXISTS gold;

-- =============================================================================
-- RAW LAYER
-- =============================================================================

CREATE TABLE IF NOT EXISTS raw.pos_sales (
    sale_id VARCHAR,
    sale_ts TIMESTAMP,
    sku_id VARCHAR,
    qty_cups INTEGER,
    unit_price DECIMAL(10, 2),
    payment_method VARCHAR,
    ingested_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS raw.weather_daily (
    weather_date DATE,
    temp_max_c DECIMAL(5, 2),
    temp_min_c DECIMAL(5, 2),
    precip_mm DECIMAL(6, 2),
    source VARCHAR DEFAULT 'open-meteo',
    ingested_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS raw.waste_daily (
    waste_date DATE,
    ingredient_id VARCHAR,
    qty_kg DECIMAL(8, 3),
    reason VARCHAR,
    ingested_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- =============================================================================
-- SILVER LAYER: DIMENSIONS & BOM
-- =============================================================================

CREATE TABLE IF NOT EXISTS silver.dim_products (
    sku_id VARCHAR PRIMARY KEY,
    sku_name VARCHAR NOT NULL,
    category VARCHAR,
    list_price DECIMAL(10, 2) NOT NULL CHECK (list_price > 0),
    is_active BOOLEAN DEFAULT TRUE
);

CREATE TABLE IF NOT EXISTS silver.dim_ingredients (
    ingredient_id VARCHAR PRIMARY KEY,
    ingredient_name VARCHAR NOT NULL,
    unit VARCHAR DEFAULT 'kg',
    yield_factor DECIMAL(5, 3) NOT NULL CHECK (yield_factor > 0 AND yield_factor <= 1),
    shelf_life_days INTEGER NOT NULL CHECK (shelf_life_days >= 1),
    unit_cost DECIMAL(10, 2) NOT NULL CHECK (unit_cost >= 0),
    supplier_moq_kg DECIMAL(8, 3) DEFAULT 1.0 CHECK (supplier_moq_kg > 0),
    lead_time_days INTEGER DEFAULT 1 CHECK (lead_time_days >= 0)
);

CREATE TABLE IF NOT EXISTS silver.bridge_recipe_bom (
    sku_id VARCHAR NOT NULL,
    ingredient_id VARCHAR NOT NULL,
    net_qty_per_cup DECIMAL(8, 4) NOT NULL CHECK (net_qty_per_cup > 0),
    PRIMARY KEY (sku_id, ingredient_id)
);

-- =============================================================================
-- SILVER LAYER: FACTS & PIPELINE RUNS
-- =============================================================================

CREATE TABLE IF NOT EXISTS silver.fct_sales_daily (
    sale_date DATE NOT NULL,
    sku_id VARCHAR NOT NULL,
    qty_cups INTEGER NOT NULL CHECK (qty_cups >= 0),
    gross_revenue DECIMAL(12, 2) NOT NULL CHECK (gross_revenue >= 0),
    PRIMARY KEY (sale_date, sku_id)
);

CREATE TABLE IF NOT EXISTS silver.fct_demand_forecast (
    run_id VARCHAR NOT NULL,
    forecast_date DATE NOT NULL,
    sku_id VARCHAR NOT NULL,
    model_name VARCHAR NOT NULL,
    yhat_p10 DECIMAL(10, 2),
    yhat_p50 DECIMAL(10, 2) NOT NULL,
    yhat_p90 DECIMAL(10, 2),
    PRIMARY KEY (run_id, forecast_date, sku_id)
);

CREATE TABLE IF NOT EXISTS silver.fct_planned_po (
    run_id VARCHAR NOT NULL,
    order_date DATE NOT NULL,
    ingredient_id VARCHAR NOT NULL,
    required_kg DECIMAL(10, 3) NOT NULL CHECK (required_kg >= 0),
    safety_stock_kg DECIMAL(10, 3) DEFAULT 0 CHECK (safety_stock_kg >= 0),
    suggested_buy_kg DECIMAL(10, 3) NOT NULL CHECK (suggested_buy_kg >= 0),
    estimated_cost DECIMAL(12, 2) NOT NULL CHECK (estimated_cost >= 0),
    approval_status VARCHAR DEFAULT 'pending',
    PRIMARY KEY (run_id, order_date, ingredient_id)
);

CREATE TABLE IF NOT EXISTS silver.fct_cashflow_weekly (
    run_id VARCHAR NOT NULL,
    week_start DATE NOT NULL,
    scenario VARCHAR NOT NULL,
    opening_cash DECIMAL(14, 2) NOT NULL,
    inflow_sales DECIMAL(14, 2) NOT NULL,
    outflow_cogs DECIMAL(14, 2) NOT NULL,
    outflow_opex DECIMAL(14, 2) NOT NULL,
    net_cashflow DECIMAL(14, 2) NOT NULL,
    ending_cash DECIMAL(14, 2) NOT NULL,
    PRIMARY KEY (run_id, week_start, scenario)
);

CREATE TABLE IF NOT EXISTS silver.pipeline_runs (
    run_id VARCHAR PRIMARY KEY,
    started_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    finished_at TIMESTAMP,
    status VARCHAR,
    rows_processed INTEGER,
    mape_score DECIMAL(6, 4),
    payload_sha256 VARCHAR
);

-- =============================================================================
-- GOLD LAYER: ANALYTICAL VIEWS
-- =============================================================================

CREATE OR REPLACE VIEW gold.v_sku_unit_economics AS
SELECT
    p.sku_id,
    p.sku_name,
    p.category,
    p.list_price,
    CAST(ROUND(SUM((b.net_qty_per_cup / i.yield_factor) * i.unit_cost), 2) AS DECIMAL(12, 2)) AS cogs_per_cup,
    CAST(ROUND(p.list_price - SUM((b.net_qty_per_cup / i.yield_factor) * i.unit_cost), 2) AS DECIMAL(12, 2)) AS gross_margin_cop,
    CAST(ROUND((p.list_price - SUM((b.net_qty_per_cup / i.yield_factor) * i.unit_cost)) / p.list_price, 4) AS DECIMAL(6, 4)) AS gross_margin_pct
FROM silver.dim_products AS p
INNER JOIN silver.bridge_recipe_bom AS b
    ON p.sku_id = b.sku_id
INNER JOIN silver.dim_ingredients AS i
    ON b.ingredient_id = i.ingredient_id
GROUP BY
    p.sku_id,
    p.sku_name,
    p.category,
    p.list_price;

CREATE OR REPLACE VIEW gold.v_daily_margin_kpi AS
SELECT
    s.sale_date,
    s.sku_id,
    e.sku_name,
    e.category,
    s.qty_cups,
    s.gross_revenue,
    CAST(ROUND(s.qty_cups * e.cogs_per_cup, 2) AS DECIMAL(14, 2)) AS total_cogs,
    CAST(ROUND(s.gross_revenue - (s.qty_cups * e.cogs_per_cup), 2) AS DECIMAL(14, 2)) AS gross_margin_cop,
    w.temp_max_c,
    w.temp_min_c,
    w.precip_mm
FROM silver.fct_sales_daily AS s
INNER JOIN gold.v_sku_unit_economics AS e
    ON s.sku_id = e.sku_id
LEFT JOIN raw.weather_daily AS w
    ON s.sale_date = w.weather_date;

CREATE OR REPLACE VIEW gold.v_pending_purchase_orders AS
SELECT
    po.run_id,
    po.order_date,
    po.ingredient_id,
    i.ingredient_name,
    i.unit,
    po.required_kg,
    po.safety_stock_kg,
    po.suggested_buy_kg,
    po.estimated_cost,
    po.approval_status
FROM silver.fct_planned_po AS po
INNER JOIN silver.dim_ingredients AS i
    ON po.ingredient_id = i.ingredient_id
WHERE po.approval_status = 'pending'
ORDER BY
    po.order_date ASC,
    i.ingredient_name ASC;
