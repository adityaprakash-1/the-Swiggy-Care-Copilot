
"""Business tools used by the Swiggy Care Copilot agent."""

from pathlib import Path
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
ORDERS_PATH = PROJECT_ROOT / "data" / "processed" / "orders_features.csv"
SEGMENTS_PATH = PROJECT_ROOT / "data" / "processed" / "customer_segments.csv"


def lookup_order(order_id):
    """Look up an order using its order ID."""

    if not order_id or not str(order_id).strip():
        return {"success": False, "message": "Please provide an order ID."}

    if not ORDERS_PATH.exists():
        return {"success": False, "message": "Order data is unavailable."}

    orders = pd.read_csv(ORDERS_PATH)
    matches = orders[orders["order_id"].astype(str) == str(order_id).strip()]

    if matches.empty:
        return {"success": False, "message": f"No order found for {order_id}."}

    order = matches.iloc[0]

    return {
        "success": True,
        "order_id": str(order["order_id"]),
        "customer_id": str(order["customer_id"]),
        "order_status": str(order.get("order_status", "Unknown")),
        "order_value_inr": float(order["order_value_inr"]),
        "refund_requested": int(order.get("refund_requested", 0)),
        "message": "Order found successfully."
    }


def lookup_customer(customer_id):
    """Look up customer segmentation information."""

    if not customer_id or not str(customer_id).strip():
        return {"success": False, "message": "Please provide a customer ID."}

    if not SEGMENTS_PATH.exists():
        return {"success": False, "message": "Customer segment data is unavailable."}

    customers = pd.read_csv(SEGMENTS_PATH)
    matches = customers[
        customers["customer_id"].astype(str) == str(customer_id).strip()
    ]

    if matches.empty:
        return {"success": False, "message": f"No customer found for {customer_id}."}

    customer = matches.iloc[0]

    return {
        "success": True,
        "customer_id": str(customer["customer_id"]),
        "segment": int(customer["segment"]),
        "total_orders": int(customer["total_orders"]),
        "avg_order_value": float(customer["avg_order_value"]),
        "refund_rate": float(customer["refund_rate"]),
        "message": "Customer information found successfully."
    }


def check_refund_risk(order_id):
    """Return the recorded refund label for an order.

    This is a data lookup, not a new model prediction or an
    authorization to approve or reject a refund.
    """

    result = lookup_order(order_id)

    if not result["success"]:
        return result

    return {
        "success": True,
        "order_id": result["order_id"],
        "refund_requested": result["refund_requested"],
        "message": (
            "Recorded refund information retrieved. "
            "A human must review high-risk refund decisions."
        )
    }


def available_tools():
    """List the tools available to the agent."""

    return [
        "lookup_order",
        "lookup_customer",
        "check_refund_risk"
    ]
