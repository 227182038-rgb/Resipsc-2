"use client";

/**
 * 21 CFR Part 11 SHA-256 hash-chained Audit Trail viewer tab.
 *
 * Accessible to `reviewer` and `admin` roles via GET /api/audit.
 */

import { useCallback, useEffect, useRef, useState } from "react";
import {
  Download,
  Loader2,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
} from "lucide-react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";

type AnyRec = Record<string, unknown>;

function rec(v: unknown): AnyRec {
  return v && typeof v === "object" && !Array.isArray(v) ? (v as AnyRec) : {};
}
function arr(v: unknown): AnyRec[] {
  return Array.isArray(v) ? (v as AnyRec[]) : [];
}
function str(v: unknown, max = 200): string {
  if (typeof v === "string") return v.slice(0, max);
  if (typeof v === "number" || typeof v === "boolean") return String(v);
  return "";
}
function errMessage(json: AnyRec, fallback: string): string {
  const err = rec(json.error);
  return str(err.message, 300) || str(json.message, 300) || fallback;
}
function escapeCsvCell(raw: unknown): string {
  const s = str(raw, 500);
  const safe = /^[=+\-@\t\r]/.test(s) ? `'${s}` : s;
  return `"${safe.replace(/"/g, '""')}"`;
}

export function AuditTrailTab({ userRole }: { userRole: "operator" | "reviewer" | "admin" }) {
  const canViewAudit = userRole === "reviewer" || userRole === "admin";
  const [data, setData] = useState<AnyRec | null>(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [actionFilter, setActionFilter] = useState("");
  const [entityFilter, setEntityFilter] = useState("");
  const [limit, setLimit] = useState("100");
  const reqSeqRef = useRef(0);
  const abortRef = useRef<AbortController | null>(null);

  const fetchAudit = useCallback(
    async (actionVal: string, entityVal: string, limitVal: string, signal?: AbortSignal) => {
      const params = new URLSearchParams();
      const n = Number(limitVal);
      params.set("limit", Number.isFinite(n) && n >= 1 ? String(Math.min(500, Math.trunc(n))) : "100");
      if (actionVal.trim()) params.set("action", actionVal.trim());
      if (entityVal.trim()) params.set("entity_id", entityVal.trim());
      const res = await fetch(`/api/audit?${params.toString()}`, { cache: "no-store", signal });
      const json = (await res.json().catch(() => ({}))) as AnyRec;
      if (!res.ok || json.status !== "ok") {
        throw new Error(errMessage(json, `Audit query failed (HTTP ${res.status})`));
      }
      return json;
    },
    [],
  );

  const load = useCallback(async () => {
    if (!canViewAudit) return;
    const seq = ++reqSeqRef.current;
    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    setBusy(true);
    setErr(null);
    try {
      const json = await fetchAudit(actionFilter, entityFilter, limit, ctrl.signal);
      if (reqSeqRef.current === seq) {
        setData(json);
      }
    } catch (e) {
      if (reqSeqRef.current === seq && !(e instanceof DOMException && e.name === "AbortError")) {
        setErr(e instanceof Error ? e.message : String(e));
      }
    } finally {
      if (reqSeqRef.current === seq) {
        setBusy(false);
      }
    }
  }, [canViewAudit, fetchAudit, actionFilter, entityFilter, limit]);

  useEffect(() => {
    if (!canViewAudit) return;
    const seq = ++reqSeqRef.current;
    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    (async () => {
      try {
        const json = await fetchAudit("", "", "100", ctrl.signal);
        if (reqSeqRef.current === seq) {
          setData(json);
          setErr(null);
        }
      } catch (e) {
        if (reqSeqRef.current === seq && !(e instanceof DOMException && e.name === "AbortError")) {
          setErr(e instanceof Error ? e.message : String(e));
        }
      }
    })();
    return () => {
      ctrl.abort();
    };
  }, [canViewAudit, fetchAudit]);

  const isLoading = busy || (canViewAudit && data === null && !err);

  const chain = rec(data?.chain);
  const events = arr(data?.events);
  const chainIntact = chain.chain_intact === true;

  const downloadCsv = () => {
    if (events.length === 0) return;
    const headers = [
      "event_id",
      "timestamp_utc",
      "user_id",
      "action",
      "entity_type",
      "entity_id",
      "reason_for_change",
      "prev_hash",
      "hash",
    ];
    const lines = [
      headers.join(","),
      ...events.map((ev) => headers.map((h) => escapeCsvCell(ev[h])).join(",")),
    ];
    const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `resipsc_audit_trail_${new Date().toISOString().slice(0, 10)}.csv`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  };

  if (!canViewAudit) {
    return (
      <Card>
        <CardHeader className="pb-2">
          <CardTitle className="flex items-center gap-2 text-base">
            <ShieldAlert className="h-4 w-4 text-amber-600" /> 21 CFR Part 11 Audit Trail
          </CardTitle>
        </CardHeader>
        <CardContent>
          <div className="rounded-md border border-amber-200 bg-amber-50 p-3 text-xs text-amber-900">
            Audit trail access requires <strong>reviewer</strong> or <strong>admin</strong> RBAC privileges
            (current role: <span className="font-mono">{userRole}</span>).
          </div>
        </CardContent>
      </Card>
    );
  }

  return (
    <Card>
      <CardHeader className="pb-2">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <CardTitle className="flex items-center gap-2 text-base">
            <ShieldCheck className="h-4 w-4 text-teal-700" /> 21 CFR Part 11 Hash-Chained Audit Trail
          </CardTitle>
          <div className="flex items-center gap-2">
            <Button
              size="sm"
              variant="outline"
              onClick={downloadCsv}
              disabled={events.length === 0}
              className="h-7 border-slate-300 text-xs"
            >
              <Download className="mr-1.5 h-3.5 w-3.5" /> Export CSV ({events.length})
            </Button>
            <Button
              size="sm"
              variant="outline"
              onClick={() => void load()}
              disabled={isLoading}
              className="h-7 border-teal-300 text-xs text-teal-800 hover:bg-teal-50"
            >
              {isLoading ? (
                <Loader2 className="mr-1.5 h-3.5 w-3.5 animate-spin" />
              ) : (
                <RefreshCw className="mr-1.5 h-3.5 w-3.5" />
              )}
              Verify &amp; Refresh
            </Button>
          </div>
        </div>
      </CardHeader>
      <CardContent className="space-y-4">
        <div
          className={`rounded-lg border p-3 ${
            data === null && !err
              ? "border-slate-200 bg-slate-50"
              : data === null || !chainIntact
                ? "border-rose-300 bg-rose-50"
                : "border-emerald-300 bg-emerald-50"
          }`}
        >
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <div className="flex items-center gap-2">
              {data === null && !err ? (
                <Loader2 className="h-4 w-4 animate-spin text-teal-700" />
              ) : data !== null && chainIntact ? (
                <ShieldCheck className="h-4 w-4 text-emerald-700" />
              ) : (
                <ShieldAlert className="h-4 w-4 text-rose-700" />
              )}
              <span className="font-bold text-slate-900">
                {data === null && !err
                  ? "Verifying SHA-256 audit hash chain…"
                  : data === null
                    ? "Unable to verify audit hash chain"
                    : chainIntact
                      ? `SHA-256 Chain Intact · ${str(chain.n_events, 12)} total events`
                      : `Hash chain break detected at event ${str(chain.broken_at_event, 12)}`}
              </span>
            </div>
            {str(chain.head_hash, 80) && (
              <span className="font-mono text-[11px] text-slate-600">
                head: {str(chain.head_hash, 16)}…
              </span>
            )}
          </div>
        </div>

        <div className="flex flex-wrap items-end gap-3 rounded-lg border border-slate-200 bg-slate-50 p-3">
          <div className="w-48">
            <label className="mb-1 block text-[11px] font-medium text-slate-600">Filter action</label>
            <Input
              value={actionFilter}
              onChange={(e) => setActionFilter(e.target.value)}
              placeholder="electronic_signature_applied"
              className="h-8 font-mono text-xs"
            />
          </div>
          <div className="w-44">
            <label className="mb-1 block text-[11px] font-medium text-slate-600">Filter batch / entity ID</label>
            <Input
              value={entityFilter}
              onChange={(e) => setEntityFilter(e.target.value)}
              placeholder="BATCH-001"
              className="h-8 font-mono text-xs"
            />
          </div>
          <div className="w-24">
            <label className="mb-1 block text-[11px] font-medium text-slate-600">Limit</label>
            <Input
              value={limit}
              onChange={(e) => setLimit(e.target.value)}
              className="h-8 font-mono text-xs"
            />
          </div>
          <Button
            size="sm"
            onClick={() => void load()}
            disabled={isLoading}
            className="h-8 bg-teal-700 text-white hover:bg-teal-800"
          >
            Apply filters
          </Button>
        </div>

        {err && (
          <div className="rounded-md border border-rose-300 bg-rose-50 p-2 text-xs text-rose-800">
            {err}
          </div>
        )}

        <div className="max-h-96 overflow-y-auto rounded-md border border-slate-200">
          <Table>
            <TableHeader className="sticky top-0 bg-slate-100">
              <TableRow>
                <TableHead className="text-[11px]">ID</TableHead>
                <TableHead className="text-[11px]">Timestamp (UTC)</TableHead>
                <TableHead className="text-[11px]">User</TableHead>
                <TableHead className="text-[11px]">Action</TableHead>
                <TableHead className="text-[11px]">Entity</TableHead>
                <TableHead className="text-[11px]">Reason</TableHead>
                <TableHead className="text-[11px]">SHA-256</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {events.map((ev, i) => (
                <TableRow key={i}>
                  <TableCell className="font-mono text-[11px]">{str(ev.event_id, 12)}</TableCell>
                  <TableCell className="whitespace-nowrap text-[11px] text-slate-600">
                    {str(ev.timestamp_utc, 26)}
                  </TableCell>
                  <TableCell className="font-mono text-[11px]">{str(ev.user_id, 40)}</TableCell>
                  <TableCell>
                    <Badge variant="outline" className="border-slate-300 font-mono text-[10px]">
                      {str(ev.action, 40)}
                    </Badge>
                  </TableCell>
                  <TableCell className="font-mono text-[11px]">
                    {str(ev.entity_type, 24)}/{str(ev.entity_id, 32)}
                  </TableCell>
                  <TableCell className="max-w-xs truncate text-[11px] text-slate-600" title={str(ev.reason_for_change, 200)}>
                    {str(ev.reason_for_change, 80) || "—"}
                  </TableCell>
                  <TableCell className="font-mono text-[10px] text-slate-500" title={str(ev.hash, 80)}>
                    {str(ev.hash, 12)}…
                  </TableCell>
                </TableRow>
              ))}
              {events.length === 0 && !isLoading && (
                <TableRow>
                  <TableCell colSpan={7} className="py-6 text-center text-xs text-slate-500">
                    No matching audit events found.
                  </TableCell>
                </TableRow>
              )}
            </TableBody>
          </Table>
        </div>
      </CardContent>
    </Card>
  );
}
