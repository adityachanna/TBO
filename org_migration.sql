-- ── Migration: organizations + agents ─────────────────────────────────────────
-- Run once against your Neon/Postgres database.
-- Safe to re-run: uses IF NOT EXISTS throughout.

-- ── 1. organizations ──────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS public.organizations (
    org_id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name            TEXT NOT NULL,
    brand_guidelines TEXT,           -- markdown / plain-text brand config; shared by all agents in org
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- auto-update updated_at on every row change
CREATE OR REPLACE FUNCTION public.set_updated_at()
RETURNS TRIGGER LANGUAGE plpgsql AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$;

DROP TRIGGER IF EXISTS trg_organizations_updated_at ON public.organizations;
CREATE TRIGGER trg_organizations_updated_at
    BEFORE UPDATE ON public.organizations
    FOR EACH ROW EXECUTE FUNCTION public.set_updated_at();

-- ── 2. agents ─────────────────────────────────────────────────────────────────
-- An agent is a TBO travel consultant.
-- Every agent belongs to exactly one organization (many agents → one org).
CREATE TABLE IF NOT EXISTS public.agents (
    agent_id        UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    org_id          UUID NOT NULL REFERENCES public.organizations(org_id) ON DELETE RESTRICT,
    name            TEXT NOT NULL,
    email           TEXT UNIQUE,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

DROP TRIGGER IF EXISTS trg_agents_updated_at ON public.agents;
CREATE TRIGGER trg_agents_updated_at
    BEFORE UPDATE ON public.agents
    FOR EACH ROW EXECUTE FUNCTION public.set_updated_at();

-- Index so fetching all agents for an org is fast
CREATE INDEX IF NOT EXISTS idx_agents_org_id ON public.agents(org_id);

-- ── Verification query ────────────────────────────────────────────────────────
-- Run after migration to confirm tables exist:
-- SELECT table_name FROM information_schema.tables
-- WHERE table_schema = 'public' AND table_name IN ('organizations', 'agents');
