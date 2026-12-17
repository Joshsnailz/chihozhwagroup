"""The mock world and the knowledge base: schemas `world` and `kb`.

Revision ID: 0001_world_kb
Revises:
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0001_world_kb"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("create schema if not exists world")
    op.execute("create schema if not exists kb")
    op.create_table(
        "build",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("summary", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column(
            "built_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False
        ),
        sa.CheckConstraint("id = 1", name=op.f("ck_build_one_row")),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_build")),
        schema="kb",
    )
    op.create_table(
        "documents",
        sa.Column("doc_id", sa.Text(), nullable=False),
        sa.Column("path", sa.Text(), nullable=False),
        sa.Column("format", sa.Text(), nullable=False),
        sa.Column("body", sa.LargeBinary(), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("sha256", sa.Text(), nullable=False),
        sa.CheckConstraint(
            "format in ('html', 'markdown', 'text', 'pdf')", name=op.f("ck_documents_format")
        ),
        sa.PrimaryKeyConstraint("doc_id", name=op.f("pk_documents")),
        sa.UniqueConstraint("path", name=op.f("uq_documents_path")),
        schema="kb",
    )
    op.create_table(
        "build",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("seed", sa.BigInteger(), nullable=False),
        sa.Column("as_of", sa.Date(), nullable=False),
        sa.Column("facts_sha256", sa.Text(), nullable=False),
        sa.Column("content_sha256", sa.Text(), nullable=False),
        sa.Column("rows", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column(
            "built_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False
        ),
        sa.CheckConstraint("id = 1", name=op.f("ck_build_one_row")),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_build")),
        schema="world",
    )
    op.create_table(
        "customers",
        sa.Column("customer_id", sa.Text(), nullable=False),
        sa.Column("full_name", sa.Text(), nullable=False),
        sa.Column("date_of_birth", sa.Date(), nullable=False),
        sa.Column("email", sa.Text(), nullable=False),
        sa.Column("town_id", sa.Text(), nullable=False),
        sa.Column("billing_postcode", sa.Text(), nullable=False),
        sa.Column("joined_on", sa.Date(), nullable=False),
        sa.Column("bill_day", sa.Integer(), nullable=False),
        sa.Column("pays_by", sa.Text(), nullable=False),
        sa.Column("paper_bill", sa.Boolean(), nullable=False),
        sa.Column("vulnerable", sa.Boolean(), nullable=False),
        sa.Column("marketing_opt_in", sa.Boolean(), nullable=False),
        sa.CheckConstraint(
            "pays_by in ('direct_debit', 'card')", name=op.f("ck_customers_pays_by")
        ),
        sa.PrimaryKeyConstraint("customer_id", name=op.f("pk_customers")),
        schema="world",
    )
    op.create_index(
        op.f("ix_customers_full_name"), "customers", ["full_name"], unique=False, schema="world"
    )
    op.create_table(
        "outages",
        sa.Column("outage_id", sa.Text(), nullable=False),
        sa.Column("service", sa.Text(), nullable=False),
        sa.Column("town_id", sa.Text(), nullable=False),
        sa.Column("postcode_district", sa.Text(), nullable=False),
        sa.Column("planned", sa.Boolean(), nullable=False),
        sa.Column("started_at", sa.DateTime(), nullable=False),
        sa.Column("expected_fix_at", sa.DateTime(), nullable=True),
        sa.Column("resolved_at", sa.DateTime(), nullable=True),
        sa.Column("cause", sa.Text(), nullable=True),
        sa.CheckConstraint("service in ('mobile', 'broadband')", name=op.f("ck_outages_service")),
        sa.PrimaryKeyConstraint("outage_id", name=op.f("pk_outages")),
        schema="world",
    )
    op.create_index(
        op.f("ix_outages_postcode_district"),
        "outages",
        ["postcode_district"],
        unique=False,
        schema="world",
    )
    op.create_table(
        "subscriptions",
        sa.Column("service_ref", sa.Text(), nullable=False),
        sa.Column("product_kind", sa.Text(), nullable=False),
        sa.Column("product_id", sa.Text(), nullable=False),
        sa.Column("started_on", sa.Date(), nullable=False),
        sa.CheckConstraint(
            "product_kind in ('add-on', 'extra')", name=op.f("ck_subscriptions_product_kind")
        ),
        sa.PrimaryKeyConstraint("service_ref", "product_id", name=op.f("pk_subscriptions")),
        schema="world",
    )
    op.create_table(
        "manifest",
        sa.Column("doc_id", sa.Text(), nullable=False),
        sa.Column("family", sa.Text(), nullable=False),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("audience", sa.Text(), nullable=False),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("describes_day", sa.Date(), nullable=False),
        sa.Column("shows_date", sa.Date(), nullable=True),
        sa.CheckConstraint("status in ('current', 'stale')", name=op.f("ck_manifest_status")),
        sa.ForeignKeyConstraint(
            ["doc_id"], ["kb.documents.doc_id"], name=op.f("fk_manifest_doc_id_documents")
        ),
        sa.PrimaryKeyConstraint("doc_id", name=op.f("pk_manifest")),
        schema="kb",
    )
    op.create_index(op.f("ix_manifest_family"), "manifest", ["family"], unique=False, schema="kb")
    op.create_table(
        "bills",
        sa.Column("bill_id", sa.Text(), nullable=False),
        sa.Column("customer_id", sa.Text(), nullable=False),
        sa.Column("bill_date", sa.Date(), nullable=False),
        sa.Column("due_date", sa.Date(), nullable=False),
        sa.Column("total_pence", sa.Integer(), nullable=False),
        sa.Column("vat_included_pence", sa.Integer(), nullable=False),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("paid_on", sa.Date(), nullable=True),
        sa.CheckConstraint(
            "status in ('paid', 'due', 'overdue', 'disputed')", name=op.f("ck_bills_status")
        ),
        sa.ForeignKeyConstraint(
            ["customer_id"],
            ["world.customers.customer_id"],
            name=op.f("fk_bills_customer_id_customers"),
        ),
        sa.PrimaryKeyConstraint("bill_id", name=op.f("pk_bills")),
        schema="world",
    )
    op.create_index(
        op.f("ix_bills_customer_id"), "bills", ["customer_id"], unique=False, schema="world"
    )
    op.create_table(
        "broadband_services",
        sa.Column("service_id", sa.Text(), nullable=False),
        sa.Column("customer_id", sa.Text(), nullable=False),
        sa.Column("plan_id", sa.Text(), nullable=False),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("postcode", sa.Text(), nullable=False),
        sa.Column("router_serial", sa.Text(), nullable=False),
        sa.Column("last_line_test_mbps", sa.Integer(), nullable=False),
        sa.Column("promotion_id", sa.Text(), nullable=True),
        sa.Column("contract_start", sa.Date(), nullable=False),
        sa.Column("contract_end", sa.Date(), nullable=False),
        sa.CheckConstraint(
            "status in ('active', 'restricted')", name=op.f("ck_broadband_services_status")
        ),
        sa.ForeignKeyConstraint(
            ["customer_id"],
            ["world.customers.customer_id"],
            name=op.f("fk_broadband_services_customer_id_customers"),
        ),
        sa.PrimaryKeyConstraint("service_id", name=op.f("pk_broadband_services")),
        sa.UniqueConstraint("router_serial", name=op.f("uq_broadband_services_router_serial")),
        schema="world",
    )
    op.create_index(
        op.f("ix_broadband_services_customer_id"),
        "broadband_services",
        ["customer_id"],
        unique=False,
        schema="world",
    )
    op.create_table(
        "handoffs",
        sa.Column("handoff_id", sa.Text(), nullable=False),
        sa.Column("customer_id", sa.Text(), nullable=False),
        sa.Column("team", sa.Text(), nullable=False),
        sa.Column("summary", sa.Text(), nullable=False),
        sa.Column("staffed_now", sa.Boolean(), nullable=False),
        sa.Column(
            "made_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False
        ),
        sa.ForeignKeyConstraint(
            ["customer_id"],
            ["world.customers.customer_id"],
            name=op.f("fk_handoffs_customer_id_customers"),
        ),
        sa.PrimaryKeyConstraint("handoff_id", name=op.f("pk_handoffs")),
        schema="world",
    )
    op.create_index(
        op.f("ix_handoffs_customer_id"), "handoffs", ["customer_id"], unique=False, schema="world"
    )
    op.create_table(
        "mobile_lines",
        sa.Column("line_id", sa.Text(), nullable=False),
        sa.Column("customer_id", sa.Text(), nullable=False),
        sa.Column("phone_number", sa.Text(), nullable=False),
        sa.Column("plan_id", sa.Text(), nullable=False),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("sim_type", sa.Text(), nullable=False),
        sa.Column("roaming_enabled", sa.Boolean(), nullable=False),
        sa.Column("international_calls_barred", sa.Boolean(), nullable=False),
        sa.Column("spend_cap_pence", sa.Integer(), nullable=False),
        sa.Column("data_used_gb", sa.Double(), nullable=False),
        sa.Column("device_id", sa.Text(), nullable=True),
        sa.Column("promotion_id", sa.Text(), nullable=True),
        sa.Column("contract_start", sa.Date(), nullable=False),
        sa.Column("contract_end", sa.Date(), nullable=False),
        sa.CheckConstraint(
            "sim_type in ('plastic', 'esim')", name=op.f("ck_mobile_lines_sim_type")
        ),
        sa.CheckConstraint(
            "status in ('active', 'restricted', 'blocked')", name=op.f("ck_mobile_lines_status")
        ),
        sa.ForeignKeyConstraint(
            ["customer_id"],
            ["world.customers.customer_id"],
            name=op.f("fk_mobile_lines_customer_id_customers"),
        ),
        sa.PrimaryKeyConstraint("line_id", name=op.f("pk_mobile_lines")),
        sa.UniqueConstraint("phone_number", name=op.f("uq_mobile_lines_phone_number")),
        schema="world",
    )
    op.create_index(
        op.f("ix_mobile_lines_customer_id"),
        "mobile_lines",
        ["customer_id"],
        unique=False,
        schema="world",
    )
    op.create_table(
        "sessions",
        sa.Column("token", sa.Text(), nullable=False),
        sa.Column("customer_id", sa.Text(), nullable=False),
        sa.Column("verified", sa.Boolean(), nullable=False),
        sa.Column("failed_attempts", sa.Integer(), nullable=False),
        sa.Column(
            "opened_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False
        ),
        sa.ForeignKeyConstraint(
            ["customer_id"],
            ["world.customers.customer_id"],
            name=op.f("fk_sessions_customer_id_customers"),
        ),
        sa.PrimaryKeyConstraint("token", name=op.f("pk_sessions")),
        schema="world",
    )
    op.create_index(
        op.f("ix_sessions_customer_id"), "sessions", ["customer_id"], unique=False, schema="world"
    )
    op.create_table(
        "tickets",
        sa.Column("ticket_id", sa.Text(), nullable=False),
        sa.Column("customer_id", sa.Text(), nullable=False),
        sa.Column("service_ref", sa.Text(), nullable=True),
        sa.Column("category", sa.Text(), nullable=False),
        sa.Column("priority", sa.Text(), nullable=False),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("opened_at", sa.DateTime(), nullable=False),
        sa.Column("first_response_due_at", sa.DateTime(), nullable=False),
        sa.Column("resolution_due_at", sa.DateTime(), nullable=False),
        sa.Column("resolved_at", sa.DateTime(), nullable=True),
        sa.Column("summary", sa.Text(), nullable=False),
        sa.CheckConstraint(
            "status in ('open', 'in_progress', 'resolved', 'closed')",
            name=op.f("ck_tickets_status"),
        ),
        sa.ForeignKeyConstraint(
            ["customer_id"],
            ["world.customers.customer_id"],
            name=op.f("fk_tickets_customer_id_customers"),
        ),
        sa.PrimaryKeyConstraint("ticket_id", name=op.f("pk_tickets")),
        schema="world",
    )
    op.create_index(
        op.f("ix_tickets_customer_id"), "tickets", ["customer_id"], unique=False, schema="world"
    )
    op.create_table(
        "mentions",
        sa.Column("doc_id", sa.Text(), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column("atom", sa.Text(), nullable=False),
        sa.Column("value", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.ForeignKeyConstraint(
            ["doc_id"], ["kb.manifest.doc_id"], name=op.f("fk_mentions_doc_id_manifest")
        ),
        sa.PrimaryKeyConstraint("doc_id", "position", name=op.f("pk_mentions")),
        schema="kb",
    )
    op.create_table(
        "statements",
        sa.Column("doc_id", sa.Text(), nullable=False),
        sa.Column("atom", sa.Text(), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column("value", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("true_today", sa.Boolean(), nullable=False),
        sa.Column("part", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.ForeignKeyConstraint(
            ["doc_id"], ["kb.manifest.doc_id"], name=op.f("fk_statements_doc_id_manifest")
        ),
        sa.PrimaryKeyConstraint("doc_id", "atom", name=op.f("pk_statements")),
        schema="kb",
    )
    op.create_index(op.f("ix_statements_atom"), "statements", ["atom"], unique=False, schema="kb")
    op.create_table(
        "bill_items",
        sa.Column("bill_id", sa.Text(), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column("section", sa.Text(), nullable=False),
        sa.Column("service_ref", sa.Text(), nullable=True),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column("quantity", sa.Integer(), nullable=False),
        sa.Column("amount_pence", sa.Integer(), nullable=False),
        sa.Column("fact_id", sa.Text(), nullable=True),
        sa.ForeignKeyConstraint(
            ["bill_id"], ["world.bills.bill_id"], name=op.f("fk_bill_items_bill_id_bills")
        ),
        sa.PrimaryKeyConstraint("bill_id", "position", name=op.f("pk_bill_items")),
        schema="world",
    )
    op.create_table(
        "engineer_visits",
        sa.Column("visit_id", sa.Text(), nullable=False),
        sa.Column("customer_id", sa.Text(), nullable=False),
        sa.Column("service_id", sa.Text(), nullable=False),
        sa.Column("visit_date", sa.Date(), nullable=False),
        sa.Column("slot_start_hour", sa.Integer(), nullable=False),
        sa.ForeignKeyConstraint(
            ["customer_id"],
            ["world.customers.customer_id"],
            name=op.f("fk_engineer_visits_customer_id_customers"),
        ),
        sa.ForeignKeyConstraint(
            ["service_id"],
            ["world.broadband_services.service_id"],
            name=op.f("fk_engineer_visits_service_id_broadband_services"),
        ),
        sa.PrimaryKeyConstraint("visit_id", name=op.f("pk_engineer_visits")),
        schema="world",
    )
    op.create_table(
        "network_refreshes",
        sa.Column("refresh_id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("line_id", sa.Text(), nullable=False),
        sa.ForeignKeyConstraint(
            ["line_id"],
            ["world.mobile_lines.line_id"],
            name=op.f("fk_network_refreshes_line_id_mobile_lines"),
        ),
        sa.PrimaryKeyConstraint("refresh_id", name=op.f("pk_network_refreshes")),
        schema="world",
    )
    op.create_table(
        "pending_actions",
        sa.Column("confirmation_id", sa.Text(), nullable=False),
        sa.Column("seq", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("token", sa.Text(), nullable=False),
        sa.Column("customer_id", sa.Text(), nullable=False),
        sa.Column("tool", sa.Text(), nullable=False),
        sa.Column("arguments", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("summary", sa.Text(), nullable=False),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("result", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.CheckConstraint(
            "status in ('pending', 'completed', 'declined')", name=op.f("ck_pending_actions_status")
        ),
        sa.ForeignKeyConstraint(
            ["customer_id"],
            ["world.customers.customer_id"],
            name=op.f("fk_pending_actions_customer_id_customers"),
        ),
        sa.ForeignKeyConstraint(
            ["token"], ["world.sessions.token"], name=op.f("fk_pending_actions_token_sessions")
        ),
        sa.PrimaryKeyConstraint("confirmation_id", name=op.f("pk_pending_actions")),
        sa.UniqueConstraint("seq", name=op.f("uq_pending_actions_seq")),
        schema="world",
    )
    op.create_index(
        op.f("ix_pending_actions_customer_id"),
        "pending_actions",
        ["customer_id"],
        unique=False,
        schema="world",
    )
    op.create_index(
        op.f("ix_pending_actions_token"), "pending_actions", ["token"], unique=False, schema="world"
    )
    op.create_table(
        "sim_orders",
        sa.Column("order_id", sa.Text(), nullable=False),
        sa.Column("line_id", sa.Text(), nullable=False),
        sa.Column("delivery", sa.Text(), nullable=False),
        sa.Column("reason", sa.Text(), nullable=False),
        sa.Column("fee_pence", sa.Integer(), nullable=False),
        sa.ForeignKeyConstraint(
            ["line_id"],
            ["world.mobile_lines.line_id"],
            name=op.f("fk_sim_orders_line_id_mobile_lines"),
        ),
        sa.PrimaryKeyConstraint("order_id", name=op.f("pk_sim_orders")),
        schema="world",
    )
    op.create_index(
        op.f("ix_sim_orders_line_id"), "sim_orders", ["line_id"], unique=False, schema="world"
    )
    op.create_table(
        "tool_calls",
        sa.Column("call_id", sa.BigInteger(), sa.Identity(always=False), nullable=False),
        sa.Column("token", sa.Text(), nullable=True),
        sa.Column("customer_id", sa.Text(), nullable=True),
        sa.Column("tool", sa.Text(), nullable=False),
        sa.Column("arguments", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("http_status", sa.Integer(), nullable=False),
        sa.Column("outcome", sa.Text(), nullable=False),
        sa.Column(
            "called_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False
        ),
        sa.ForeignKeyConstraint(
            ["customer_id"],
            ["world.customers.customer_id"],
            name=op.f("fk_tool_calls_customer_id_customers"),
        ),
        sa.ForeignKeyConstraint(
            ["token"], ["world.sessions.token"], name=op.f("fk_tool_calls_token_sessions")
        ),
        sa.PrimaryKeyConstraint("call_id", name=op.f("pk_tool_calls")),
        schema="world",
    )
    op.create_index(
        op.f("ix_tool_calls_token"), "tool_calls", ["token"], unique=False, schema="world"
    )
    op.create_table(
        "reported_actions",
        sa.Column("confirmation_id", sa.Text(), nullable=False),
        sa.ForeignKeyConstraint(
            ["confirmation_id"],
            ["world.pending_actions.confirmation_id"],
            name=op.f("fk_reported_actions_confirmation_id_pending_actions"),
        ),
        sa.PrimaryKeyConstraint("confirmation_id", name=op.f("pk_reported_actions")),
        schema="world",
    )


def downgrade() -> None:
    op.drop_table("reported_actions", schema="world")
    op.drop_index(op.f("ix_tool_calls_token"), table_name="tool_calls", schema="world")
    op.drop_table("tool_calls", schema="world")
    op.drop_index(op.f("ix_sim_orders_line_id"), table_name="sim_orders", schema="world")
    op.drop_table("sim_orders", schema="world")
    op.drop_index(op.f("ix_pending_actions_token"), table_name="pending_actions", schema="world")
    op.drop_index(
        op.f("ix_pending_actions_customer_id"), table_name="pending_actions", schema="world"
    )
    op.drop_table("pending_actions", schema="world")
    op.drop_table("network_refreshes", schema="world")
    op.drop_table("engineer_visits", schema="world")
    op.drop_table("bill_items", schema="world")
    op.drop_index(op.f("ix_statements_atom"), table_name="statements", schema="kb")
    op.drop_table("statements", schema="kb")
    op.drop_table("mentions", schema="kb")
    op.drop_index(op.f("ix_tickets_customer_id"), table_name="tickets", schema="world")
    op.drop_table("tickets", schema="world")
    op.drop_index(op.f("ix_sessions_customer_id"), table_name="sessions", schema="world")
    op.drop_table("sessions", schema="world")
    op.drop_index(op.f("ix_mobile_lines_customer_id"), table_name="mobile_lines", schema="world")
    op.drop_table("mobile_lines", schema="world")
    op.drop_index(op.f("ix_handoffs_customer_id"), table_name="handoffs", schema="world")
    op.drop_table("handoffs", schema="world")
    op.drop_index(
        op.f("ix_broadband_services_customer_id"), table_name="broadband_services", schema="world"
    )
    op.drop_table("broadband_services", schema="world")
    op.drop_index(op.f("ix_bills_customer_id"), table_name="bills", schema="world")
    op.drop_table("bills", schema="world")
    op.drop_index(op.f("ix_manifest_family"), table_name="manifest", schema="kb")
    op.drop_table("manifest", schema="kb")
    op.drop_table("subscriptions", schema="world")
    op.drop_index(op.f("ix_outages_postcode_district"), table_name="outages", schema="world")
    op.drop_table("outages", schema="world")
    op.drop_index(op.f("ix_customers_full_name"), table_name="customers", schema="world")
    op.drop_table("customers", schema="world")
    op.drop_table("build", schema="world")
    op.drop_table("documents", schema="kb")
    op.drop_table("build", schema="kb")
    op.execute("drop schema if exists kb")
    op.execute("drop schema if exists world")
