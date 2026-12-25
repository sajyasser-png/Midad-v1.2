import dotenv from "dotenv";
dotenv.config();
dotenv.config({ path: ".env.local" });
import { GoogleGenAI, Modality, ThinkingLevel } from "@google/genai";
import express from "express";
import path from "path";
import fs from "fs";
import os from "os";
import http from "http";
import crypto from "crypto";
import zlib from "zlib";
import { pipeline } from "stream/promises";
import { execFile } from "child_process";
import { promisify } from "util";
import cors from "cors";
import * as grpc from "@grpc/grpc-js";
import * as protoLoader from "@grpc/proto-loader";
import { createOpenCodeRuntimeManager } from "./server/opencodeRuntime";
import { createDevToProdSyncManager } from "./server/devProdSync";
import { MIDAD_PWA_MANIFEST } from "./server/pwaManifest";

// Android Termux / Ubuntu proot-distro guard:
// Node's os.networkInterfaces() can throw EACCES/uv_interface_addresses under Android SELinux.
try {
  os.networkInterfaces();
} catch {
  try {
    (os as any).networkInterfaces = () => ({
      lo: [
        {
          address: "127.0.0.1",
          netmask: "255.0.0.0",
          family: "IPv4",
          mac: "00:00:00:00:00:00",
          internal: true,
          cidr: "127.0.0.1/8",
        },
      ],
    });
  } catch {
    // Ignore if immutable
  }
}

const execFileAsync = promisify(execFile);

export interface WebSearchResult {
  title: string;
  url: string;
  snippet: string;
}

// Runtime internal failover targets only (never used as UI catalog list)
const ACTIVE_GEMINI_TEXT_MODELS = ["gemini-3.1-flash-lite", "gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-3.6-flash", "gemini-2.5-flash-lite", "gemini-3-flash-preview"];
const ACTIVE_GEMINI_IMAGE_MODELS = ["gemini-2.5-flash-image", "gemini-3.1-flash-image", "gemini-3-pro-image-preview"];

function createGeminiClient(apiKey: string): GoogleGenAI {
  return new GoogleGenAI({
    apiKey,
    apiVersion: "v1beta",
    httpOptions: {
      headers: {
        "User-Agent": "aistudio-build",
      },
    },
  });
}

function normalizeGeminiModel(model: string | undefined, kind: "text" | "tts" | "image" | "transcribe" = "text"): string {
  const clean = (model || "").trim();
  if (!clean) {
    if (kind === "tts") return "gemini-3.8-flash-lite-tts";
    if (kind === "image") return "gemini-3.1-flash-image";
    if (kind === "transcribe") return "gemini-3.5-transcribe";
    return "gemini-3.1-flash-lite";
  }
  if (kind === "tts" && !clean.toLowerCase().includes("tts")) {
    return "gemini-3.8-flash-lite-tts";
  }
  return clean;
}

function decodeHtmlEntities(input: string): string {
  return input
    .replace(/&amp;/g, "&")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'")
    .replace(/&nbsp;/g, " ")
    .replace(/&#x([0-9a-fA-F]+);/g, (_, hex) => String.fromCharCode(parseInt(hex, 16)))
    .replace(/&#(\d+);/g, (_, dec) => String.fromCharCode(parseInt(dec, 10)));
}

function stripHtmlTags(input: string): string {
  return decodeHtmlEntities(input.replace(/<[^>]*>/g, " "))
    .replace(/\s+/g, " ")
    .trim();
}

function extractCleanSearchQuery(raw: string): string {
  const cleaned = (raw || "")
    .replace(/```[\s\S]*?```/g, " ")
    .replace(/https?:\/\/\S+/g, " ")
    .replace(/[\r\n\t]+/g, " ")
    .replace(/\s+/g, " ")
    .trim();
  if (!cleaned) return "";
  return cleaned.length > 180 ? cleaned.slice(0, 180).trim() : cleaned;
}

function buildShortKeywordQuery(query: string): string {
  const stopWords = new Set([
    "ما", "هو", "هي", "هم", "هل", "كم", "أين", "اين", "متى", "كيف", "لماذا", "من", "في", "عن", "على",
    "إلى", "الى", "أم", "ام", "أو", "او", "وكم", "وما", "وهل", "عدد", "حكم", "التي", "الذي", "الذين",
    "اذكر", "بإيجاز", "بايجاز", "أجب", "اجب", "اكتب", "اشرح", "حدثني", "وضح", "لخص", "ماهو", "ماهي",
    "what", "is", "are", "was", "were", "the", "a", "an", "how", "many", "much", "when", "where", "who",
    "why", "which", "and", "or", "in", "on", "of", "for", "to", "about"
  ]);
  const tokens = query
    .replace(/[؟?!.,،؛:"'()[\]{}]/g, " ")
    .split(/\s+/)
    .map((t) => t.trim())
    .filter((t) => t.length >= 2 && !stopWords.has(t.toLowerCase()));
  if (tokens.length === 0) return query.split(/\s+/).slice(0, 4).join(" ");
  return tokens.slice(0, 4).join(" ");
}

function normalizeDuckDuckGoUrl(rawHref: string): string {
  let href = decodeHtmlEntities((rawHref || "").trim());
  if (href.startsWith("//")) {
    href = `https:${href}`;
  }
  try {
    if (href.includes("duckduckgo.com/l/") || href.includes("uddg=")) {
      const urlObj = new URL(href.startsWith("http") ? href : `https://duckduckgo.com${href}`);
      const uddg = urlObj.searchParams.get("uddg");
      if (uddg) return decodeURIComponent(uddg);
    }
    if (href.startsWith("http://") || href.startsWith("https://")) {
      return href;
    }
  } catch {
    // ignore invalid url
  }
  return "";
}

async function searchDuckDuckGoHtml(query: string): Promise<WebSearchResult[]> {
  const results: WebSearchResult[] = [];
  try {
    const body = new URLSearchParams({ q: query, kl: "xa-ar" }).toString();
    const res = await fetch("https://html.duckduckgo.com/html/", {
      method: "POST",
      headers: {
        "Content-Type": "application/x-www-form-urlencoded",
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36",
        "Accept-Language": "ar,en-US;q=0.9,en;q=0.8",
      },
      body,
      signal: AbortSignal.timeout(8000),
    });
    if (!res.ok) return results;
    const html = await res.text();

    const blockRegex = /<div[^>]*class="[^"]*result__body[^"]*"[^>]*>([\s\S]*?)<\/div>\s*<\/div>/gi;
    let match: RegExpExecArray | null;
    while ((match = blockRegex.exec(html)) !== null && results.length < 8) {
      const block = match[1];
      const linkMatch = block.match(/<a[^>]*class="[^"]*result__a[^"]*"[^>]*href="([^"]+)"[^>]*>([\s\S]*?)<\/a>/i);
      const snippetMatch = block.match(/<(?:a|div|span)[^>]*class="[^"]*result__snippet[^"]*"[^>]*>([\s\S]*?)<\/(?:a|div|span)>/i);
      if (linkMatch) {
        const url = normalizeDuckDuckGoUrl(linkMatch[1]);
        const title = stripHtmlTags(linkMatch[2]);
        const snippet = snippetMatch ? stripHtmlTags(snippetMatch[1]) : "";
        if (url && title) {
          results.push({ title, url, snippet });
        }
      }
    }

    if (results.length === 0) {
      const fallbackLinkRegex = /<a[^>]*class="[^"]*result__a[^"]*"[^>]*href="([^"]+)"[^>]*>([\s\S]*?)<\/a>/gi;
      while ((match = fallbackLinkRegex.exec(html)) !== null && results.length < 8) {
        const url = normalizeDuckDuckGoUrl(match[1]);
        const title = stripHtmlTags(match[2]);
        if (url && title) {
          results.push({ title, url, snippet: "" });
        }
      }
    }
  } catch (err) {
    console.warn("[WebSearch-DDG-HTML] Error:", (err as any)?.message || err);
  }
  return results;
}

async function searchDuckDuckGoLite(query: string): Promise<WebSearchResult[]> {
  const results: WebSearchResult[] = [];
  try {
    const body = new URLSearchParams({ q: query }).toString();
    const res = await fetch("https://lite.duckduckgo.com/lite/", {
      method: "POST",
      headers: {
        "Content-Type": "application/x-www-form-urlencoded",
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36",
      },
      body,
      signal: AbortSignal.timeout(8000),
    });
    if (!res.ok) return results;
    const html = await res.text();
    const linkRegex = /<a[^>]*rel="nofollow"[^>]*href="([^"]+)"[^>]*class="[^"]*result-link[^"]*"[^>]*>([\s\S]*?)<\/a>/gi;
    const snippetRegex = /<td[^>]*class="[^"]*result-snippet[^"]*"[^>]*>([\s\S]*?)<\/td>/gi;

    const links: { url: string; title: string }[] = [];
    const snippets: string[] = [];
    let m: RegExpExecArray | null;
    while ((m = linkRegex.exec(html)) !== null && links.length < 8) {
      const url = normalizeDuckDuckGoUrl(m[1]);
      const title = stripHtmlTags(m[2]);
      if (url && title) links.push({ url, title });
    }
    while ((m = snippetRegex.exec(html)) !== null && snippets.length < 8) {
      snippets.push(stripHtmlTags(m[1]));
    }
    links.forEach((l, i) => {
      results.push({ title: l.title, url: l.url, snippet: snippets[i] || "" });
    });
  } catch (err) {
    console.warn("[WebSearch-DDG-Lite] Error:", (err as any)?.message || err);
  }
  return results;
}

async function searchDuckDuckGoInstant(query: string): Promise<WebSearchResult[]> {
  const results: WebSearchResult[] = [];
  try {
    const res = await fetch(
      `https://api.duckduckgo.com/?q=${encodeURIComponent(query)}&format=json&no_html=1&skip_disambig=1`,
      { signal: AbortSignal.timeout(6000) }
    );
    if (!res.ok) return results;
    const data: any = await res.json();
    if (data.AbstractURL && data.AbstractText) {
      results.push({
        title: data.Heading || query,
        url: data.AbstractURL,
        snippet: data.AbstractText,
      });
    }
    if (Array.isArray(data.RelatedTopics)) {
      for (const topic of data.RelatedTopics) {
        if (topic?.FirstURL && topic?.Text && results.length < 6) {
          results.push({
            title: topic.Text.split(" - ")[0].slice(0, 90),
            url: topic.FirstURL,
            snippet: topic.Text,
          });
        } else if (Array.isArray(topic?.Topics)) {
          for (const sub of topic.Topics) {
            if (sub?.FirstURL && sub?.Text && results.length < 6) {
              results.push({
                title: sub.Text.split(" - ")[0].slice(0, 90),
                url: sub.FirstURL,
                snippet: sub.Text,
              });
            }
          }
        }
      }
    }
  } catch (err) {
    console.warn("[WebSearch-DDG-IA] Error:", (err as any)?.message || err);
  }
  return results;
}

async function searchWikipedia(query: string): Promise<WebSearchResult[]> {
  const results: WebSearchResult[] = [];
  const hasArabic = /[\u0600-\u06FF]/.test(query);
  const langs = hasArabic ? ["ar", "en"] : ["en", "ar"];

  for (const lang of langs) {
    try {
      const url = `https://${lang}.wikipedia.org/w/api.php?action=query&list=search&srsearch=${encodeURIComponent(query)}&srlimit=4&utf8=1&format=json`;
      const res = await fetch(url, {
        headers: { "User-Agent": "MidadAlRahman/1.0 (https://midad.app)" },
        signal: AbortSignal.timeout(6000),
      });
      if (!res.ok) continue;
      const data: any = await res.json();
      const items = data?.query?.search;
      if (Array.isArray(items)) {
        for (const item of items) {
          if (item?.title) {
            results.push({
              title: `${item.title} - ويكيبيديا`,
              url: `https://${lang}.wikipedia.org/wiki/${encodeURIComponent(item.title.replace(/ /g, "_"))}`,
              snippet: stripHtmlTags(item.snippet || ""),
            });
          }
        }
      }
      if (results.length >= 4) break;
    } catch (err) {
      console.warn(`[WebSearch-Wiki-${lang}] Error:`, (err as any)?.message || err);
    }
  }
  return results;
}

async function performWebSearch(rawQuery: string): Promise<{ results: WebSearchResult[]; query: string }> {
  const query = extractCleanSearchQuery(rawQuery);
  if (!query) return { results: [], query: "" };

  const [htmlResults, wikiResults] = await Promise.all([
    searchDuckDuckGoHtml(query),
    searchWikipedia(query),
  ]);

  let combined = [...htmlResults, ...wikiResults];

  if (combined.length < 3) {
    const [liteResults, iaResults] = await Promise.all([
      searchDuckDuckGoLite(query),
      searchDuckDuckGoInstant(query),
    ]);
    combined = [...combined, ...liteResults, ...iaResults];
  }

  if (combined.length < 2) {
    const shortQuery = buildShortKeywordQuery(query);
    if (shortQuery && shortQuery !== query) {
      const [shortWiki, shortHtml] = await Promise.all([
        searchWikipedia(shortQuery),
        searchDuckDuckGoHtml(shortQuery),
      ]);
      combined = [...combined, ...shortHtml, ...shortWiki];
      if (combined.length < 2 && shortQuery.split(/\s+/).length > 2) {
        const coreQuery = shortQuery.split(/\s+/).slice(0, 2).join(" ");
        const coreWiki = await searchWikipedia(coreQuery);
        combined = [...combined, ...coreWiki];
      }
    }
  }

  const seenUrls = new Set<string>();
  const deduped: WebSearchResult[] = [];
  for (const item of combined) {
    if (!item.url || seenUrls.has(item.url)) continue;
    seenUrls.add(item.url);
    deduped.push({
      title: item.title || item.url,
      url: item.url,
      snippet: (item.snippet || "").slice(0, 320),
    });
    if (deduped.length >= 7) break;
  }

  return { results: deduped, query };
}

function extractThinkingAndContent(rawContent: string, nativeReasoning?: string): { thinking: string; content: string } {
  let content = rawContent || "";
  const thoughtParts: string[] = [];

  if (nativeReasoning && nativeReasoning.trim()) {
    thoughtParts.push(nativeReasoning.trim());
  }

  const thinkRegex = /<think>([\s\S]*?)<\/think>/gi;
  let match: RegExpExecArray | null;
  while ((match = thinkRegex.exec(content)) !== null) {
    if (match[1]?.trim()) {
      thoughtParts.push(match[1].trim());
    }
  }
  content = content.replace(thinkRegex, "").trim();

  // Also handle unclosed <think> tag if model truncated inside thought block
  const unclosedThink = content.match(/<think>([\s\S]*)$/i);
  if (unclosedThink) {
    if (unclosedThink[1]?.trim()) {
      thoughtParts.push(unclosedThink[1].trim());
    }
    content = content.slice(0, unclosedThink.index).trim();
  }

  // Strip stray orphan </think> if model omitted opening <think>
  content = content.replace(/<\/think>/gi, "").trim();

  const combinedThinking = thoughtParts.join("\n\n---\n\n").trim();
  return { thinking: combinedThinking, content };
}

function mergeContinuedText(existing: string, nextChunk: string): string {
  const prev = existing || "";
  const next = nextChunk || "";
  if (!next) return prev;
  if (!prev) return next;
  // Avoid duplicating an overlapping tail/head boundary if continuation repeated last words
  const maxOverlap = Math.min(prev.length, next.length, 80);
  for (let len = maxOverlap; len >= 12; len--) {
    if (prev.endsWith(next.slice(0, len))) {
      return prev + next.slice(len);
    }
  }
  const needsSpace =
    !/[\s\n\r،.؛:؟!(\[{«"']$/.test(prev) &&
    !/^[\s\n\r،.؛:؟!)\]}»"']/.test(next) &&
    /[a-zA-Z0-9\u0600-\u06FF]$/.test(prev) &&
    /^[a-zA-Z0-9\u0600-\u06FF]/.test(next);
  return needsSpace ? `${prev} ${next}` : `${prev}${next}`;
}

async function startServer() {
  const app = express();
  app.set("trust proxy", 1);
  const PORT = Number(process.env.PORT) || 3000;

  app.use(cors());
  app.use(express.json({ limit: "250mb" }));
  app.use(express.urlencoded({ limit: "250mb", extended: true }));

  const isPlaceholderSecret = (rawVal: string | undefined): boolean => {
    if (!rawVal || typeof rawVal !== "string") return true;
    let v = rawVal.trim();
    if ((v.startsWith('"') && v.endsWith('"')) || (v.startsWith("'") && v.endsWith("'"))) {
      v = v.slice(1, -1).trim();
    }
    const lower = v.toLowerCase();
    return (
      !v ||
      v.startsWith("YOUR_") ||
      v.startsWith("MY_") ||
      lower === "public" ||
      lower === "anonymous" ||
      lower === "anon" ||
      lower === "none" ||
      lower === "free" ||
      lower === "undefined" ||
      lower === "null"
    );
  };

  const getEnvKey = (val: string | undefined): string | undefined => {
    if (isPlaceholderSecret(val)) return undefined;
    let v = val!.trim();
    if ((v.startsWith('"') && v.endsWith('"')) || (v.startsWith("'") && v.endsWith("'"))) {
      v = v.slice(1, -1).trim();
    }
    if (v.length < 8) return undefined;
    return v;
  };

  const cleanOptionalParam = (val: string | undefined): string | undefined => {
    if (isPlaceholderSecret(val)) return undefined;
    let v = val!.trim();
    if ((v.startsWith('"') && v.endsWith('"')) || (v.startsWith("'") && v.endsWith("'"))) {
      v = v.slice(1, -1).trim();
    }
    return v || undefined;
  };

  const getFinalKey = (apiKey: string | undefined): string | undefined => {
    return getEnvKey(apiKey) || getEnvKey(process.env.GEMINI_API_KEY) || getEnvKey(process.env.API_KEY);
  };

  const extractBearerToken = (authHeader: string | string[] | undefined): string | undefined => {
    const raw = Array.isArray(authHeader) ? authHeader[0] : authHeader;
    if (!raw || typeof raw !== "string") return undefined;
    const match = raw.match(/^\s*Bearer\s+(.+)$/i);
    return match ? match[1].trim() : undefined;
  };

  const getCandidateGeminiKeys = (
    apiKey: string | undefined,
    authHeader?: string | string[]
  ): Array<{ key: string; source: "app" | "bearer" | "env_gemini" | "env_api" }> => {
    const bearer = extractBearerToken(authHeader);
    const sources: Array<{ raw: string | undefined; source: "app" | "bearer" | "env_gemini" | "env_api" }> = [
      { raw: apiKey, source: "app" },
      { raw: bearer, source: "bearer" },
      { raw: process.env.GEMINI_API_KEY, source: "env_gemini" },
      { raw: process.env.API_KEY, source: "env_api" },
    ];
    const seen = new Set<string>();
    const out: Array<{ key: string; source: "app" | "bearer" | "env_gemini" | "env_api" }> = [];
    for (const item of sources) {
      const cleaned = getEnvKey(item.raw);
      if (cleaned && !seen.has(cleaned)) {
        seen.add(cleaned);
        out.push({ key: cleaned, source: item.source });
      }
    }
    return out;
  };

  const getServerEnvKeyForProvider = (provider: string): string | undefined => {
    switch (provider) {
      case "gemini":
        return getEnvKey(process.env.GEMINI_API_KEY) || getEnvKey(process.env.API_KEY);
      case "groq":
        return getEnvKey(process.env.GROQ_API_KEY);
      case "deepseek":
        return getEnvKey(process.env.DEEPSEEK_API_KEY);
      case "openrouter":
        return getEnvKey(process.env.OPENROUTER_API_KEY);
      case "kilogateway":
        return (
          getEnvKey(process.env.KILOGATEWAY_API_KEY) ||
          getEnvKey(process.env.KILO_API_KEY) ||
          getEnvKey(process.env.KILO_TOKEN)
        );
      case "routeway":
        return getEnvKey(process.env.ROUTEWAY_API_KEY);
      case "pollinations":
      case "pollinations_text":
        return getEnvKey(process.env.POLLINATIONS_API_KEY);
      case "mistral":
        return getEnvKey(process.env.MISTRAL_API_KEY);
      case "huggingface":
        return getEnvKey(process.env.HF_API_KEY) || getEnvKey(process.env.HUGGINGFACE_API_KEY);
      case "alphagenome":
        return getEnvKey(process.env.ALPHAGENOME_API_KEY);
      case "deepmind_med":
      case "vertex":
        return (
          getEnvKey(process.env.VERTEX_ACCESS_TOKEN) ||
          getEnvKey(process.env.GOOGLE_CLOUD_ACCESS_TOKEN) ||
          getEnvKey(process.env.HF_API_KEY) ||
          getEnvKey(process.env.HUGGINGFACE_API_KEY)
        );
      default:
        return undefined;
    }
  };

  const resolveProviderApiKey = (
    provider: string,
    bodyApiKey?: string,
    authHeader?: string | string[]
  ): { key?: string; source: "app" | "bearer" | "env" | "public" } => {
    const appKey = getEnvKey(bodyApiKey);
    if (appKey) return { key: appKey, source: "app" };
    const bearerKey = getEnvKey(extractBearerToken(authHeader));
    if (bearerKey) return { key: bearerKey, source: "bearer" };
    const envKey = getServerEnvKeyForProvider(provider);
    if (envKey) return { key: envKey, source: "env" };
    return { key: undefined, source: "public" };
  };

  let activeOpenCodeRuntime: ReturnType<typeof createOpenCodeRuntimeManager> | null = null;

  // Multi-backend Keyless Public Inference Engine (uncapped responses, auto-continuation on length, zero 256-token cutoffs)
  const pickPollinationsClassicModel = (requestedModel?: string): string => {
    const clean = String(requestedModel || "").trim().toLowerCase();
    if (clean === "openai" || clean === "openai-fast" || clean === "openai-large" || clean === "openai-reasoning") {
      return clean;
    }
    return "openai-fast";
  };

  async function callKeylessPublicChat(params: {
    requestedProvider: string;
    requestedModel?: string;
    messages: any[];
    temperature?: number;
    max_tokens?: number;
    response_format?: any;
    enableWebSearch?: boolean;
    enableDeepThinking?: boolean;
    searchQuery?: string;
  }): Promise<{
    ok: boolean;
    status: number;
    data: any;
    thinking?: string;
    sources?: WebSearchResult[];
    searchQueries?: string[];
    backendUsed?: string;
  }> {
    const baseMessages = Array.isArray(params.messages) && params.messages.length > 0
      ? params.messages.map((m: any) => ({
          role: m?.role === "system" || m?.role === "assistant" ? m.role : "user",
          content: typeof m?.content === "string" ? m.content : JSON.stringify(m?.content ?? ""),
        }))
      : [{ role: "user", content: "مرحباً" }];

    const lastUserMsg = [...baseMessages].reverse().find((m) => m.role === "user");
    const rawUserText = lastUserMsg?.content || "";
    const isJsonMode = params.response_format?.type === "json_object";

    let webSources: WebSearchResult[] = [];
    let searchQueries: string[] = [];
    const workingMessages = baseMessages.map((m) => ({ ...m }));

    if (params.enableWebSearch && rawUserText.trim()) {
      try {
        const searchOutcome = await performWebSearch(params.searchQuery || rawUserText);
        if (searchOutcome.query) searchQueries.push(searchOutcome.query);
        webSources = searchOutcome.results;
        if (webSources.length > 0) {
          const formattedSources = webSources
            .map((s, idx) => `[${idx + 1}] ${s.title}\nالرابط: ${s.url}\nالملخص: ${s.snippet || "—"}`)
            .join("\n\n");
          const webBlock =
            `\n\n=== نتائج بحث الويب الحية للاستعلام: "${searchOutcome.query}" ===\n${formattedSources}\n` +
            `=== تعليمات التوثيق ===\n- استند إلى نتائج البحث الحية أعلاه ووثّق المراجع بصيغة Markdown [العنوان](الرابط) دون اختلاق روابط.`;
          const sysIdx = workingMessages.findIndex((m) => m.role === "system");
          if (sysIdx !== -1) {
            workingMessages[sysIdx].content += webBlock;
          } else {
            workingMessages.unshift({ role: "system", content: webBlock.trim() });
          }
        }
      } catch (err) {
        console.warn("[KeylessPublicChat-WebSearch] Warning:", (err as any)?.message || err);
      }
    }

    if (params.enableDeepThinking && !isJsonMode) {
      const thinkDirective =
        "\n\n[تعليمات التفكير العميق]: فكّر بمنهجية وتحليل علمي متعمق خطوة بخطوة داخل وسوم <think>...</think> باللغة العربية أولاً، ثم اكتب الإجابة النهائية الكاملة والمنظمة بعد </think>.";
      const sysIdx = workingMessages.findIndex((m) => m.role === "system");
      if (sysIdx !== -1) {
        workingMessages[sysIdx].content += thinkDirective;
      } else {
        workingMessages.unshift({ role: "system", content: thinkDirective.trim() });
      }
    }

    if (isJsonMode) {
      const jsonNote = "\n\nCRITICAL: Output ONLY valid raw JSON matching the requested schema. No markdown fences or extra text.";
      const sysIdx = workingMessages.findIndex((m) => m.role === "system");
      if (sysIdx !== -1) {
        workingMessages[sysIdx].content += jsonNote;
      } else {
        workingMessages.unshift({ role: "system", content: jsonNote.trim() });
      }
    }

    const buildNormalizedSuccess = (rawContent: string, rawReasoning: string, backendUsed: string, resolvedModel?: string) => {
      const extracted = extractThinkingAndContent(rawContent, rawReasoning);
      let finalContent = extracted.content.trim();
      let finalThinking = extracted.thinking.trim();
      if (!finalContent && finalThinking) {
        finalContent = finalThinking;
        finalThinking = "";
      }
      if (isJsonMode) {
        const jsonMatch = finalContent.match(/\{[\s\S]*\}|\[[\s\S]*\]/);
        if (jsonMatch) finalContent = jsonMatch[0];
      }
      return {
        ok: true,
        status: 200,
        thinking: finalThinking || undefined,
        sources: webSources.length > 0 ? webSources : undefined,
        searchQueries: searchQueries.length > 0 ? searchQueries : undefined,
        backendUsed,
        data: {
          id: `midad_public_${Date.now()}`,
          object: "chat.completion",
          created: Math.floor(Date.now() / 1000),
          model: resolvedModel || (params.requestedModel ? `${params.requestedModel} (public)` : `${params.requestedProvider}/public`),
          choices: [
            {
              index: 0,
              message: {
                role: "assistant",
                content: finalContent,
                ...(finalThinking ? { reasoning_content: finalThinking } : {}),
              },
              finish_reason: "stop",
            },
          ],
          _midadMeta: {
            thinking: finalThinking || undefined,
            sources: webSources.length > 0 ? webSources : undefined,
            searchQueries: searchQueries.length > 0 ? searchQueries : undefined,
            webSearchUsed: !!params.enableWebSearch,
            deepThinkingUsed: !!params.enableDeepThinking,
            authSource: "public",
            keylessBackend: backendUsed,
          },
        },
      };
    };

    const errors: string[] = [];

    // Backend 1: Pollinations OpenAI-compatible Classic API with Bearer public (+ brief burst retry & length auto-continuation)
    const classicModel = pickPollinationsClassicModel(params.requestedModel);
    const callPollinationsOpenAI = async (msgs: any[]) => {
      return fetch("https://text.pollinations.ai/openai", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: "Bearer public",
          "User-Agent": "MidadAlRahman/1.0",
        },
        body: JSON.stringify({
          model: classicModel,
          messages: msgs,
          ...(typeof params.temperature === "number" ? { temperature: params.temperature } : {}),
          ...(params.max_tokens && params.max_tokens > 0 ? { max_tokens: params.max_tokens } : {}),
          ...(isJsonMode ? { response_format: { type: "json_object" } } : {}),
        }),
        signal: AbortSignal.timeout(180000),
      });
    };

    let pollinationsIpLimited = false;
    let pollinationsCooldownSec = 0;

    const extractRetrySeconds = (resp: Response, bodyText: string): number => {
      const hdr = Number(resp.headers.get("retry-after"));
      if (Number.isFinite(hdr) && hdr > 0) return hdr;
      const bodyMatch = bodyText.match(/retry\s+after\s+(\d+)\s*s/i);
      if (bodyMatch) {
        const val = Number(bodyMatch[1]);
        if (Number.isFinite(val) && val > 0) return val;
      }
      return 0;
    };

    const runPollinationsOpenAIPass = async (): Promise<ReturnType<typeof buildNormalizedSuccess> | null> => {
      let pResp = await callPollinationsOpenAI(workingMessages);
      let rawText = await pResp.text();
      if (pResp.status === 402 || pResp.status === 429) {
        const retrySec = extractRetrySeconds(pResp, rawText);
        if (/every\s+45\s+seconds|FREE_LIMIT/i.test(rawText)) {
          pollinationsIpLimited = true;
          pollinationsCooldownSec = retrySec || 45;
        }
        if (retrySec > 0 && retrySec <= 12) {
          await new Promise((r) => setTimeout(r, retrySec * 1000 + 600));
          pResp = await callPollinationsOpenAI(workingMessages);
          rawText = await pResp.text();
          if (pResp.ok) {
            pollinationsIpLimited = false;
            pollinationsCooldownSec = 0;
          }
        }
      }
      if (pResp.ok) {
        const parsed: any = JSON.parse(rawText);
        const choice = parsed?.choices?.[0];
        const msg = choice?.message;
        let content = typeof msg?.content === "string" ? msg.content : "";
        let reasoning = typeof msg?.reasoning_content === "string" ? msg.reasoning_content : (typeof msg?.reasoning === "string" ? msg.reasoning : "");
        let finishReason = String(choice?.finish_reason || "");
        let contStep = 0;
        while (!isJsonMode && finishReason === "length" && content.trim() && contStep < 3) {
          contStep++;
          const contMsgs = [
            ...workingMessages,
            { role: "assistant", content },
            { role: "user", content: "أكمل رسالتك مباشرة من آخر كلمة توقفت عندها تماماً دون إعادة أو مقدمة." },
          ];
          const cResp = await callPollinationsOpenAI(contMsgs).catch(() => null);
          if (!cResp || !cResp.ok) break;
          const cParsed: any = await cResp.json().catch(() => null);
          const cChoice = cParsed?.choices?.[0];
          const cText = typeof cChoice?.message?.content === "string" ? cChoice.message.content : "";
          if (!cText.trim()) break;
          content = mergeContinuedText(content, cText);
          finishReason = String(cChoice?.finish_reason || "");
        }
        if (content.trim() || reasoning.trim()) {
          return buildNormalizedSuccess(content, reasoning, `pollinations:${classicModel}`);
        }
        errors.push("pollinations-openai:empty");
      } else {
        errors.push(`pollinations-openai:${pResp.status}`);
      }
      return null;
    };

    const callKiloAnonymousAttempt = async (
      endpointUrl: string,
      modelId: string,
      msgs: any[],
      backendTag: string
    ): Promise<ReturnType<typeof buildNormalizedSuccess> | null> => {
      try {
        const kHeaders: Record<string, string> = {
          "Content-Type": "application/json",
          Authorization: "Bearer anonymous",
          "HTTP-Referer": "https://kilocode.ai",
          "X-Title": "Midad Al Rahman",
        };
        const runKiloOnce = (mList: any[]) =>
          fetch(endpointUrl, {
            method: "POST",
            headers: kHeaders,
            body: JSON.stringify({
              model: mList ? modelId : modelId,
              messages: mList,
              ...(typeof params.temperature === "number" ? { temperature: params.temperature } : {}),
              ...(params.max_tokens && params.max_tokens > 0 ? { max_tokens: params.max_tokens } : {}),
              ...(isJsonMode ? { response_format: { type: "json_object" } } : {}),
            }),
            signal: AbortSignal.timeout(90000),
          });

        let kResp = await runKiloOnce(workingMessages);
        if (kResp.status === 429) {
          await new Promise((r) => setTimeout(r, 1500));
          kResp = await runKiloOnce(workingMessages);
        }
        const kText = await kResp.text();
        if (!kResp.ok) {
          errors.push(`${backendTag}(${modelId}):${kResp.status}`);
          return null;
        }
        const kJson: any = JSON.parse(kText);
        const choice = kJson?.choices?.[0];
        const msg = choice?.message;
        let content = typeof msg?.content === "string" ? msg.content : "";
        let reasoning =
          typeof msg?.reasoning_content === "string"
            ? msg.reasoning_content
            : typeof msg?.reasoning === "string"
              ? msg.reasoning
              : "";
        let finishReason = String(choice?.finish_reason || "");
        let contStep = 0;
        while (!isJsonMode && finishReason === "length" && (content.trim() || reasoning.trim()) && contStep < 3) {
          contStep++;
          const seed = content.trim() ? content : reasoning;
          const contResp = await runKiloOnce([
            ...workingMessages,
            { role: "assistant", content: seed },
            { role: "user", content: "أكمل رسالتك مباشرة من آخر كلمة توقفت عندها تماماً دون إعادة أو مقدمة." },
          ]).catch(() => null);
          if (!contResp || !contResp.ok) break;
          const cJson: any = await contResp.json().catch(() => null);
          const cChoice = cJson?.choices?.[0];
          const cText = typeof cChoice?.message?.content === "string" ? cChoice.message.content : "";
          if (!cText.trim()) break;
          content = mergeContinuedText(content, cText);
          finishReason = String(cChoice?.finish_reason || "");
        }
        if (content.trim() || reasoning.trim()) {
          const actualModel = typeof kJson?.model === "string" && kJson.model.trim() ? kJson.model.trim() : modelId;
          return buildNormalizedSuccess(content, reasoning, `${backendTag}:${actualModel}`, `${actualModel} (anonymous)`);
        }
        errors.push(`${backendTag}(${modelId}):empty`);
        return null;
      } catch (e: any) {
        errors.push(`${backendTag}(${modelId}):${e?.message || e}`);
        return null;
      }
    };

    const runKiloAnonymousBackend = async (): Promise<ReturnType<typeof buildNormalizedSuccess> | null> => {
      const kiloEndpoint =
        params.requestedProvider === "kilogateway"
          ? "https://api.kilo.ai/api/gateway/chat/completions"
          : "https://api.kilo.ai/api/openrouter/chat/completions";
      const reqClean = String(params.requestedModel || "").trim();
      const candidates: string[] = [];
      if (reqClean && (reqClean.endsWith(":free") || reqClean.endsWith("-free") || reqClean === "openrouter/free" || reqClean === "kilo-auto/free")) {
        candidates.push(reqClean);
      }
      for (const fallbackId of [
        "nvidia/nemotron-3.5-lightning:free",
        "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
        "openrouter/free",
        "nvidia/nemotron-3.5-super-vl:free",
        "reflection/beam-free",
        "recursive/flint-v1.0:free",
      ]) {
        if (!candidates.includes(fallbackId)) candidates.push(fallbackId);
      }
      for (const candModel of candidates) {
        const resKilo = await callKiloAnonymousAttempt(kiloEndpoint, candModel, workingMessages, "kilo-anonymous");
        if (resKilo) return resKilo;
      }
      return null;
    };

    // For non-Pollinations providers, prefer genuine OpenRouter/Kilo Anonymous models BEFORE Pollinations (gpt-6-luna-classic)
    if (params.requestedProvider !== "pollinations_text") {
      const kiloOutcome = await runKiloAnonymousBackend();
      if (kiloOutcome) return kiloOutcome;
    } else {
      try {
        const pOutcome = await runPollinationsOpenAIPass();
        if (pOutcome) return pOutcome;
      } catch (e: any) {
        errors.push(`pollinations-openai:${e?.message || e}`);
      }
    }

    // Backend 2: Pollinations Root Text POST Endpoint (skip if Pollinations already flagged 45s per-IP limit)
    if (!pollinationsIpLimited) {
      try {
        let pPost = await fetch("https://text.pollinations.ai/", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            Authorization: "Bearer public",
          },
          body: JSON.stringify({
            messages: workingMessages,
            model: "openai",
            jsonMode: isJsonMode,
          }),
          signal: AbortSignal.timeout(180000),
        });
        let txt = await pPost.text();
        if (pPost.status === 402 || pPost.status === 429) {
          const retrySec = extractRetrySeconds(pPost, txt);
          if (/every\s+45\s+seconds|FREE_LIMIT/i.test(txt)) {
            pollinationsIpLimited = true;
            if (!pollinationsCooldownSec) pollinationsCooldownSec = retrySec || 45;
          } else if (retrySec <= 10) {
            await new Promise((r) => setTimeout(r, (retrySec || 2.5) * 1000 + 400));
            pPost = await fetch("https://text.pollinations.ai/", {
              method: "POST",
              headers: {
                "Content-Type": "application/json",
                Authorization: "Bearer public",
              },
              body: JSON.stringify({
                messages: workingMessages,
                model: "openai",
                jsonMode: isJsonMode,
              }),
              signal: AbortSignal.timeout(180000),
            });
            txt = await pPost.text();
          }
        }
        if (pPost.ok && txt.trim() && !/^\s*<!doctype/i.test(txt)) {
          return buildNormalizedSuccess(txt, "", "pollinations-post:openai");
        }
        errors.push(`pollinations-post:${pPost.status}`);
      } catch (e: any) {
        errors.push(`pollinations-post:${e?.message || e}`);
      }
    }

    // Backend 3: Local managed OpenCode Serve (Bearer public / local runtime without cloud IP throttling)
    if (activeOpenCodeRuntime) {
      try {
        const srvStatus = await activeOpenCodeRuntime.getServerStatus();
        const activeServeUrl = srvStatus?.externalServerUrl;
        if (activeServeUrl && (srvStatus.mode === "managed-opencode-serve" || srvStatus.mode === "external-opencode-serve")) {
          const prefix = srvStatus.apiVersion === "v2" ? "/api" : "";
          const sRes = await fetch(`${activeServeUrl}${prefix}/session`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ title: `public-${params.requestedProvider}` }),
            signal: AbortSignal.timeout(5000),
          });
          if (sRes.ok) {
            const sJson: any = await sRes.json().catch(() => null);
            const sid = sJson?.id ? String(sJson.id) : "";
            if (sid) {
              try {
                const combinedPrompt = workingMessages
                  .map((m) => `${m.role === "system" ? "[System]\n" : m.role === "assistant" ? "[Assistant]\n" : ""}${m.content}`)
                  .join("\n\n");
                const msgUrl =
                  srvStatus.apiVersion === "v2"
                    ? `${activeServeUrl}/api/session/${encodeURIComponent(sid)}/prompt`
                    : `${activeServeUrl}/session/${encodeURIComponent(sid)}/message`;
                for (const localOcModel of ["big-pickle", "nemotron-3.5-lightning-free", "flint-40b-free"]) {
                  const msgBody =
                    srvStatus.apiVersion === "v2"
                      ? { agent: "build", model: `opencode/${localOcModel}`, parts: [{ type: "text", text: combinedPrompt }] }
                      : { agent: "build", model: { providerID: "opencode", modelID: localOcModel }, parts: [{ type: "text", text: combinedPrompt }] };
                  const mRes = await fetch(msgUrl, {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify(msgBody),
                    signal: AbortSignal.timeout(90000),
                  });
                  if (mRes.ok) {
                    const mJson: any = await mRes.json().catch(() => null);
                    const parts: any[] = Array.isArray(mJson?.parts) ? mJson.parts : [];
                    const txt = parts.filter((p) => p?.type === "text" && typeof p.text === "string").map((p) => p.text).join("").trim();
                    const reasoningTxt = parts.filter((p) => p?.type === "reasoning" && typeof p.text === "string").map((p) => p.text).join("\n").trim();
                    if ((txt || reasoningTxt) && !mJson?.info?.error) {
                      return buildNormalizedSuccess(txt || reasoningTxt, txt ? reasoningTxt : "", `opencode-local-serve:${localOcModel}`);
                    }
                  }
                }
                errors.push("opencode-local-serve:empty");
              } finally {
                await fetch(`${activeServeUrl}${prefix}/session/${encodeURIComponent(sid)}`, { method: "DELETE" }).catch(() => {});
              }
            }
          }
        }
      } catch (e: any) {
        errors.push(`opencode-local-serve:${e?.message || e}`);
      }
    }

    // Backend 4: OpenCode Free Uncapped Public Models HTTP (Bearer public)
    for (const ocFreeModel of ["big-pickle", "nemotron-3.5-lightning-free", "flint-40b-free"]) {
      try {
        const ocResp = await fetch("https://opencode.ai/inference/openai/v1/chat/completions", {
          method: "POST",
          headers: buildOpenCodeHeaders("public"),
          body: JSON.stringify({
            model: ocFreeModel,
            messages: workingMessages,
            ...(typeof params.temperature === "number" ? { temperature: params.temperature } : {}),
            ...(params.max_tokens && params.max_tokens > 0 ? { max_tokens: params.max_tokens } : {}),
            ...(isJsonMode ? { response_format: { type: "json_object" } } : {}),
          }),
          signal: AbortSignal.timeout(120000),
        });
        if (ocResp.ok) {
          const ocJson: any = await ocResp.json().catch(() => null);
          const msg = ocJson?.choices?.[0]?.message;
          const content = typeof msg?.content === "string" ? msg.content : "";
          const reasoning = typeof msg?.reasoning_content === "string" ? msg.reasoning_content : (typeof msg?.reasoning === "string" ? msg.reasoning : "");
          if (content.trim() || reasoning.trim()) {
            return buildNormalizedSuccess(content, reasoning, `opencode-public:${ocFreeModel}`);
          }
        }
        errors.push(`opencode-public(${ocFreeModel}):${ocResp.status}`);
      } catch (e: any) {
        errors.push(`opencode-public(${ocFreeModel}):${e?.message || e}`);
      }
    }

    // If Pollinations was requested and failed, try Kilo Anonymous before local OpenCode / Pollinations retry
    if (params.requestedProvider === "pollinations_text") {
      const kiloFallbackOutcome = await runKiloAnonymousBackend();
      if (kiloFallbackOutcome) return kiloFallbackOutcome;
    }

    // Backend 5: Pollinations OpenAI + Root/GET fallback (last resort for non-Pollinations providers)
    if (params.requestedProvider !== "pollinations_text") {
      try {
        const pOutcome = await runPollinationsOpenAIPass();
        if (pOutcome) return pOutcome;
      } catch (e: any) {
        errors.push(`pollinations-openai:${e?.message || e}`);
      }
    }

    // Backend 6: Pollinations GET Prompt Endpoint fallback
    if (!pollinationsIpLimited) {
      try {
        const compactPrompt = workingMessages
          .slice(-8)
          .map((m) => `${m.role}: ${m.content}`)
          .join("\n\n")
          .slice(0, 6500);
        const getResp = await fetch(
          `https://text.pollinations.ai/${encodeURIComponent(compactPrompt)}?model=openai`,
          {
            headers: { Authorization: "Bearer public" },
            signal: AbortSignal.timeout(90000),
          }
        );
        const getText = await getResp.text();
        if (getResp.ok && getText.trim() && !/^\s*<!doctype/i.test(getText) && !/Free limit reached/i.test(getText)) {
          return buildNormalizedSuccess(getText, "", "pollinations-get:openai");
        }
        errors.push(`pollinations-get:${getResp.status}`);
      } catch (e: any) {
        errors.push(`pollinations-get:${e?.message || e}`);
      }
    }

    // Backend 7: If Pollinations was the only available keyless route and gave a bounded IP cooldown, wait it out cleanly
    if (pollinationsCooldownSec > 0 && pollinationsCooldownSec <= 48) {
      try {
        await new Promise((r) => setTimeout(r, pollinationsCooldownSec * 1000 + 800));
        const pRetry = await runPollinationsOpenAIPass();
        if (pRetry) return pRetry;
      } catch (e: any) {
        errors.push(`pollinations-cooldown-retry:${e?.message || e}`);
      }
    }

    return {
      ok: false,
      status: 503,
      data: {
        error: {
          message: `تعذر الحصول على استجابة من البوابات العامة المجانية مؤقتاً (${errors.join(", ")}). يمكنك المحاولة بعد ثوانٍ أو إضافة مفتاح API في الإعدادات.`,
        },
      },
    };
  }

  // Provider environment key presence check (boolean only — never leaks secrets)
  app.get("/api/providers/status", (_req, res) => {
    res.json({
      gemini: Boolean(getServerEnvKeyForProvider("gemini")),
      groq: Boolean(getServerEnvKeyForProvider("groq")),
      deepseek: Boolean(getServerEnvKeyForProvider("deepseek")),
      openrouter: Boolean(getServerEnvKeyForProvider("openrouter")),
      kilogateway: Boolean(getServerEnvKeyForProvider("kilogateway")),
      routeway: Boolean(getServerEnvKeyForProvider("routeway")),
      pollinations: Boolean(getServerEnvKeyForProvider("pollinations")),
      pollinations_text: Boolean(getServerEnvKeyForProvider("pollinations_text")),
      mistral: Boolean(getServerEnvKeyForProvider("mistral")),
      huggingface: Boolean(getServerEnvKeyForProvider("huggingface")),
      alphagenome: Boolean(getServerEnvKeyForProvider("alphagenome")),
      deepmind_med: Boolean(getServerEnvKeyForProvider("deepmind_med")),
      vertex: Boolean(
        cleanOptionalParam(process.env.VERTEX_PROJECT_ID) &&
          (getEnvKey(process.env.VERTEX_ACCESS_TOKEN) || getEnvKey(process.env.GOOGLE_CLOUD_ACCESS_TOKEN))
      ),
    });
  });

  const extractErrorMessage = (e: any, defaultMsg: string): string => {
    try {
      const msg = e?.message || "";
      const jsonMatch = msg.match(/\{.*\}/s);
      if (jsonMatch) {
        const parsed = JSON.parse(jsonMatch[0]);
        if (parsed.error?.message) return parsed.error.message;
      }
      return msg || defaultMsg;
    } catch {
      return e?.message || defaultMsg;
    }
  };

  const UPLOADS_DIR = path.join(process.cwd(), ".midad-uploads");
  try {
    fs.mkdirSync(UPLOADS_DIR, { recursive: true });
  } catch {
    // ignore
  }

  const MIME_BY_EXT: Record<string, string> = {
    ".txt": "text/plain; charset=utf-8",
    ".md": "text/markdown; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".csv": "text/csv; charset=utf-8",
    ".ts": "text/typescript; charset=utf-8",
    ".tsx": "text/typescript; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".jsx": "text/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".cjs": "application/javascript; charset=utf-8",
    ".py": "text/x-python; charset=utf-8",
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".xml": "application/xml; charset=utf-8",
    ".svg": "image/svg+xml",
    ".sql": "application/sql; charset=utf-8",
    ".yaml": "text/yaml; charset=utf-8",
    ".yml": "text/yaml; charset=utf-8",
    ".sh": "application/x-sh; charset=utf-8",
    ".pdf": "application/pdf",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".ogg": "audio/ogg",
    ".m4a": "audio/mp4",
    ".flac": "audio/flac",
    ".mp4": "video/mp4",
    ".webm": "video/webm",
    ".mov": "video/quicktime",
    ".mkv": "video/x-matroska",
    ".zip": "application/zip",
  };

  const TEXT_EXTENSIONS = new Set([
    ".txt", ".md", ".markdown", ".json", ".jsonl", ".csv", ".tsv", ".ts", ".tsx", ".js", ".jsx",
    ".mjs", ".cjs", ".py", ".rb", ".go", ".rs", ".java", ".kt", ".swift", ".c", ".cpp", ".h", ".hpp",
    ".cs", ".php", ".html", ".htm", ".css", ".scss", ".sass", ".less", ".xml", ".svg", ".sql",
    ".yaml", ".yml", ".toml", ".ini", ".cfg", ".conf", ".env", ".sh", ".bash", ".zsh", ".ps1",
    ".bat", ".cmd", ".dockerfile", ".gitignore", ".log", ".tex", ".bib", ".srt", ".vtt", ".diff", ".patch",
  ]);

  function sanitizeUploadFileName(rawName: string): string {
    const base = path.basename(rawName || "file.bin").replace(/[<>:"/\\|?*\x00-\x1f]/g, "_").trim();
    return base || `file_${Date.now()}.bin`;
  }

  function resolveUploadedFileSafe(storedName: string): string | null {
    const clean = path.basename(storedName || "");
    if (!clean || clean === "." || clean === "..") return null;
    const target = path.resolve(UPLOADS_DIR, clean);
    if (!target.startsWith(UPLOADS_DIR + path.sep)) return null;
    return target;
  }

  function inferMimeType(fileName: string, providedMime?: string): string {
    const cleanProvided = (providedMime || "").split(";")[0].trim();
    if (cleanProvided && cleanProvided !== "application/octet-stream") {
      return cleanProvided;
    }
    const ext = path.extname(fileName).toLowerCase();
    return MIME_BY_EXT[ext] || cleanProvided || "application/octet-stream";
  }

  function inspectSavedFile(absPath: string, mimeType: string) {
    const stat = fs.statSync(absPath);
    const size = stat.size;
    const ext = path.extname(absPath).toLowerCase();
    const sampleSize = Math.min(size, 8192);
    const sampleBuf = Buffer.alloc(sampleSize);
    if (sampleSize > 0) {
      const fd = fs.openSync(absPath, "r");
      try {
        fs.readSync(fd, sampleBuf, 0, sampleSize, 0);
      } finally {
        fs.closeSync(fd);
      }
    }
    const hasNullBytes = sampleBuf.includes(0);
    const isText =
      !hasNullBytes &&
      (TEXT_EXTENSIONS.has(ext) ||
        mimeType.startsWith("text/") ||
        mimeType.includes("json") ||
        mimeType.includes("xml") ||
        mimeType.includes("javascript") ||
        mimeType.includes("typescript") ||
        mimeType.includes("svg") ||
        size === 0 ||
        !mimeType.startsWith("image/") && !mimeType.startsWith("video/") && !mimeType.startsWith("audio/") && mimeType !== "application/pdf");

    let textContent: string | undefined;
    let lineCount: number | undefined;
    let truncated = false;

    if (isText && size > 0) {
      const MAX_INLINE_BYTES = 350_000;
      const readBytes = Math.min(size, MAX_INLINE_BYTES);
      const buf = Buffer.alloc(readBytes);
      const fd = fs.openSync(absPath, "r");
      try {
        fs.readSync(fd, buf, 0, readBytes, 0);
      } finally {
        fs.closeSync(fd);
      }
      textContent = buf.toString("utf8");
      truncated = size > MAX_INLINE_BYTES;
      if (!truncated) {
        lineCount = textContent.split("\n").length;
      } else {
        lineCount = textContent.split("\n").length;
      }
    }

    return { size, isText, textContent, lineCount, truncated };
  }

  // Unrestricted Streaming File Upload Endpoint (any file type, any size, read & edit workspace integration)
  app.post("/api/files/upload", async (req, res) => {
    req.setTimeout(0);
    res.setTimeout(0);
    try {
      fs.mkdirSync(UPLOADS_DIR, { recursive: true });
      const rawNameHeader = String(req.headers["x-file-name"] || "uploaded-file.bin");
      let decodedName = rawNameHeader;
      try {
        decodedName = decodeURIComponent(rawNameHeader);
      } catch {
        decodedName = rawNameHeader;
      }
      const safeOriginalName = sanitizeUploadFileName(decodedName);
      const fileId = `up_${Date.now().toString(36)}_${crypto.randomBytes(4).toString("hex")}`;
      const storedName = `${fileId}_${safeOriginalName}`;
      const destPath = path.join(UPLOADS_DIR, storedName);
      const rawMime = String(req.headers["x-file-mime"] || "");
      const mimeType = inferMimeType(safeOriginalName, rawMime);
      const mode = String(req.headers["x-file-mode"] || "edit") === "read" ? "read" : "edit";

      const hasher = crypto.createHash("sha256");
      const writeStream = fs.createWriteStream(destPath);

      await new Promise<void>((resolve, reject) => {
        req.on("data", (chunk: Buffer) => {
          hasher.update(chunk);
        });
        req.on("error", (err) => {
          writeStream.destroy();
          reject(err);
        });
        writeStream.on("error", (err) => reject(err));
        writeStream.on("finish", () => resolve());
        req.pipe(writeStream);
      });

      const sha256 = hasher.digest("hex");
      const meta = inspectSavedFile(destPath, mimeType);
      const relativePath = path.relative(process.cwd(), destPath).replace(/\\/g, "/");

      return res.json({
        ok: true,
        id: fileId,
        storedName,
        name: safeOriginalName,
        size: meta.size,
        mimeType,
        relativePath,
        url: `/api/files/download/${encodeURIComponent(storedName)}`,
        mode,
        isText: meta.isText,
        lineCount: meta.lineCount,
        textContent: meta.textContent,
        truncated: meta.truncated,
        sha256,
      });
    } catch (e: any) {
      return res.status(500).json({ error: e?.message || "فشل رفع الملف على الخادم" });
    }
  });

  app.get("/api/files/list", (_req, res) => {
    try {
      fs.mkdirSync(UPLOADS_DIR, { recursive: true });
      const entries = fs
        .readdirSync(UPLOADS_DIR, { withFileTypes: true })
        .filter((e) => e.isFile())
        .map((e) => {
          const full = path.join(UPLOADS_DIR, e.name);
          const st = fs.statSync(full);
          return {
            storedName: e.name,
            relativePath: `.midad-uploads/${e.name}`,
            url: `/api/files/download/${encodeURIComponent(e.name)}`,
            size: st.size,
            updatedAt: st.mtimeMs,
          };
        })
        .sort((a, b) => b.updatedAt - a.updatedAt);
      res.json({ files: entries });
    } catch (e: any) {
      res.status(500).json({ error: e?.message || "Failed to list files" });
    }
  });

  app.post("/api/files/save-edit", (req, res) => {
    try {
      const { storedName, content } = req.body || {};
      const absPath = resolveUploadedFileSafe(String(storedName || ""));
      if (!absPath) {
        return res.status(400).json({ error: "اسم الملف غير صالح" });
      }
      fs.mkdirSync(UPLOADS_DIR, { recursive: true });
      fs.writeFileSync(absPath, String(content ?? ""), "utf8");
      const stat = fs.statSync(absPath);
      return res.json({
        ok: true,
        storedName: path.basename(absPath),
        relativePath: `.midad-uploads/${path.basename(absPath)}`,
        url: `/api/files/download/${encodeURIComponent(path.basename(absPath))}`,
        size: stat.size,
      });
    } catch (e: any) {
      return res.status(500).json({ error: e?.message || "فشل حفظ تعديل الملف" });
    }
  });

  app.get("/api/files/download/:storedName", (req, res) => {
    try {
      const absPath = resolveUploadedFileSafe(String(req.params.storedName || ""));
      if (!absPath || !fs.existsSync(absPath)) {
        return res.status(404).json({ error: "الملف غير موجود" });
      }
      const stat = fs.statSync(absPath);
      const mimeType = inferMimeType(absPath);
      const forceDownload = req.query.download === "1";
      res.setHeader("Content-Type", mimeType);
      res.setHeader("Accept-Ranges", "bytes");
      res.setHeader(
        "Content-Disposition",
        `${forceDownload ? "attachment" : "inline"}; filename*=UTF-8''${encodeURIComponent(path.basename(absPath))}`
      );
      const range = req.headers.range;
      if (range && stat.size > 0) {
        const match = range.match(/bytes=(\d*)-(\d*)/);
        if (match) {
          const start = match[1] ? parseInt(match[1], 10) : 0;
          const end = match[2] ? Math.min(parseInt(match[2], 10), stat.size - 1) : stat.size - 1;
          if (start <= end && start < stat.size) {
            res.status(206);
            res.setHeader("Content-Range", `bytes ${start}-${end}/${stat.size}`);
            res.setHeader("Content-Length", end - start + 1);
            fs.createReadStream(absPath, { start, end }).pipe(res);
            return;
          }
        }
      }
      res.setHeader("Content-Length", stat.size);
      fs.createReadStream(absPath).pipe(res);
    } catch (e: any) {
      res.status(500).json({ error: e?.message || "تعذر قراءة الملف" });
    }
  });

  // Real Live Web Search Endpoint
  app.post("/api/search", async (req, res) => {
    const { query } = req.body || {};
    if (!query || typeof query !== "string" || !query.trim()) {
      return res.status(400).json({ error: "Search query is required" });
    }
    try {
      const searchData = await performWebSearch(query);
      return res.json(searchData);
    } catch (e: any) {
      return res.status(500).json({ error: e?.message || "Web search failed" });
    }
  });

  // Helper to build Gemini config following Gemini 2.5/3/4 & grounding rules
  function buildGeminiConfig(
    currentModel: string,
    systemInstruction: string | undefined,
    config: any,
    useNativeGoogleSearch: boolean = true
  ) {
    const isGemini4 = currentModel.startsWith("gemini-4");
    const isGemini3 = currentModel.startsWith("gemini-3");
    const isGemini25 = currentModel.startsWith("gemini-2.5");
    const isJsonOutput = config?.responseMimeType === "application/json";

    let finalSystem = systemInstruction || "";
    const geminiConfig: any = {};
    if (config?.responseMimeType) geminiConfig.responseMimeType = config.responseMimeType;
    if (config?.maxOutputTokens && Number(config.maxOutputTokens) > 0) {
      geminiConfig.maxOutputTokens = Number(config.maxOutputTokens);
    }

    // Gemini 4 models reject explicit sampling params (temperature, topP, topK, thinkingBudget)
    if (!isGemini4 && config?.temperature !== undefined) {
      geminiConfig.temperature = config.temperature;
    }

    // Do NOT combine responseMimeType with googleSearch
    if (useNativeGoogleSearch && config?.enableWebSearch && !isJsonOutput) {
      geminiConfig.tools = [{ googleSearch: {} }];
    }

    if (config?.enableDeepThinking && !isJsonOutput) {
      if (config?.maxOutputTokens && Number(config.maxOutputTokens) > 0) {
        geminiConfig.maxOutputTokens = Number(config.maxOutputTokens);
      }
      if (isGemini4 || isGemini3) {
        geminiConfig.thinkingConfig = {
          thinkingLevel: isGemini4 ? ThinkingLevel.HIGH : ThinkingLevel.MEDIUM,
          includeThoughts: true,
        };
      } else if (isGemini25) {
        geminiConfig.thinkingConfig = {
          thinkingBudget: 2048,
          includeThoughts: true,
        };
      } else {
        finalSystem = `${finalSystem ? `${finalSystem}\n\n` : ""}قبل كتابة الإجابة النهائية، ضع تفكيرك المنهجي والتحليلي العميق باللغة العربية داخل وسوم <think>...</think> ثم اكتب الإجابة النهائية بعد </think>.`;
      }
    }

    if (finalSystem) geminiConfig.systemInstruction = finalSystem;
    return geminiConfig;
  }

  function extractGeminiMetadata(response: any) {
    const candidate = response?.candidates?.[0];
    const parts = candidate?.content?.parts || [];
    let thinking = "";
    let answer = "";

    for (const part of parts) {
      if (!part?.text) continue;
      if (part.thought) {
        thinking += (thinking ? "\n" : "") + part.text;
      } else {
        answer += part.text;
      }
    }

    if (!answer && typeof response?.text === "string" && !thinking) {
      answer = response.text;
    }

    const tagExtracted = extractThinkingAndContent(answer, thinking);

    const groundingChunks = candidate?.groundingMetadata?.groundingChunks || [];
    const seen = new Set<string>();
    const sources: WebSearchResult[] = [];
    for (const chunk of groundingChunks) {
      const uri = chunk?.web?.uri;
      if (uri && !seen.has(uri)) {
        seen.add(uri);
        sources.push({
          title: chunk?.web?.title || uri,
          url: uri,
          snippet: "",
        });
      }
    }

    const searchQueries: string[] = Array.isArray(candidate?.groundingMetadata?.webSearchQueries)
      ? candidate.groundingMetadata.webSearchQueries
      : [];

    return {
      content: tagExtracted.content.trim(),
      thinking: tagExtracted.thinking.trim() || undefined,
      sources: sources.length > 0 ? sources : undefined,
      searchQueries: searchQueries.length > 0 ? searchQueries : undefined,
    };
  }

  function appendWebSearchToGeminiSystem(
    systemInstruction: string | undefined,
    searchQuery: string,
    webSources: WebSearchResult[]
  ): string {
    const base = systemInstruction ? `${systemInstruction}\n\n` : "";
    if (webSources.length > 0) {
      const formatted = webSources
        .map((s, idx) => `[${idx + 1}] ${s.title}\nالرابط: ${s.url}\nالملخص: ${s.snippet || "—"}`)
        .join("\n\n");
      return (
        `${base}=== نتائج بحث الويب الحية للاستعلام: "${searchQuery}" ===\n` +
        `${formatted}\n` +
        `=== تعليمات التوثيق ===\n` +
        `- استند إلى نتائج البحث الحية أعلاه عند الحاجة ووثّق إجابتك بالروابط الفعلية بصيغة Markdown مثل [العنوان](الرابط) دون اختلاق روابط.`
      );
    }
    return `${base}[ملاحظة: أُجري بحث ويب حي عن "${searchQuery}"؛ أجب بدقة وأمانة علمية دون اختلاق مصادر.]`;
  }

  // Helper to inline uploaded text attachments into keyless chat messages
  function buildTextMessagesWithAttachments(rawMessages: any[]): Array<{ role: string; content: string }> {
    return rawMessages.map((m: any) => {
      let combinedText = typeof m?.content === "string" ? m.content : JSON.stringify(m?.content ?? "");
      const attachments = Array.isArray(m?.attachments) ? m.attachments : [];
      if (attachments.length > 0) {
        const details: string[] = [];
        for (const att of attachments) {
          if (!att) continue;
          const storedName = String(att.storedName || "");
          const absPath = storedName ? resolveUploadedFileSafe(storedName) : null;
          let detail = `- ملف: "${att.name || storedName}" (${att.mimeType || "غير محدد"})`;
          if (absPath && fs.existsSync(absPath) && att.isText !== false) {
            try {
              const stat = fs.statSync(absPath);
              const maxRead = Math.min(stat.size, 250_000);
              if (maxRead > 0) {
                const buf = Buffer.alloc(maxRead);
                const fd = fs.openSync(absPath, "r");
                try { fs.readSync(fd, buf, 0, maxRead, 0); } finally { fs.closeSync(fd); }
                if (!buf.subarray(0, Math.min(8192, buf.length)).includes(0)) {
                  detail += `\n\`\`\`\n${buf.toString("utf8")}\n\`\`\``;
                }
              }
            } catch { /* ignore */ }
          } else if (typeof att.textContent === "string" && att.textContent) {
            detail += `\n\`\`\`\n${att.textContent}\n\`\`\``;
          }
          details.push(detail);
        }
        if (details.length > 0) {
          combinedText = `${combinedText}\n\n=== الملفات المرفقة ===\n${details.join("\n\n")}`;
        }
      }
      return {
        role: m?.role === "system" || m?.role === "assistant" ? m.role : "user",
        content: combinedText,
      };
    });
  }

  // Gemini Text Generate Endpoint (supports in-app key, env key, and Bearer public keyless fallback)
  app.post("/api/gemini/generate", async (req, res) => {
    const { apiKey, model, messages, config } = req.body;
    const candidateKeys = getCandidateGeminiKeys(apiKey, req.headers.authorization);
    const requestedModel = normalizeGeminiModel(model, "text");
    const safeMessages = Array.isArray(messages) ? messages : [{ role: "user", content: String(req.body.prompt || "") }];

    // Keyless Bearer public execution when user placed no key in app or env
    if (candidateKeys.length === 0) {
      const keylessMsgs = buildTextMessagesWithAttachments(safeMessages);
      const keylessRes = await callKeylessPublicChat({
        requestedProvider: "gemini",
        requestedModel,
        messages: keylessMsgs,
        temperature: config?.temperature,
        max_tokens: config?.maxOutputTokens,
        response_format: config?.responseMimeType === "application/json" ? { type: "json_object" } : undefined,
        enableWebSearch: !!config?.enableWebSearch,
        enableDeepThinking: !!config?.enableDeepThinking,
      });
      if (!keylessRes.ok) {
        return res.status(keylessRes.status || 503).json({
          error: keylessRes.data?.error?.message || "تعذر الاتصال بالبوابة العامة مؤقتاً.",
        });
      }
      return res.json({
        content: keylessRes.data?.choices?.[0]?.message?.content || "",
        thinking: keylessRes.thinking,
        sources: keylessRes.sources,
        searchQueries: keylessRes.searchQueries,
        model: `${requestedModel} (public)`,
        authSource: "public",
      });
    }

    const modelsToTry = config?.disableAutoFallback
      ? [requestedModel]
      : Array.from(new Set([requestedModel, ...ACTIVE_GEMINI_TEXT_MODELS]));

    let lastError: any = null;
    const baseSystemInstruction =
      safeMessages
        .filter((m: any) => m.role === "system")
        .map((m: any) => m.content)
        .join("\n\n") || config?.systemInstruction;

    const nonSystem = safeMessages.filter((m: any) => m.role !== "system");
    if (nonSystem.length === 0) {
      nonSystem.push({ role: "user", content: "مرحباً" });
    }

    const geminiUploadedFilesCache = new Map<string, { uri: string; mimeType: string }>();

    async function buildGeminiContentsWithAttachments(ai: GoogleGenAI, rawMessages: any[]) {
      const contents: any[] = [];
      for (const m of rawMessages) {
        const parts: any[] = [];
        const baseText = typeof m.content === "string" ? m.content : JSON.stringify(m.content);
        const attachments = Array.isArray(m.attachments) ? m.attachments : [];
        let combinedText = baseText;

        if (attachments.length > 0) {
          const summaries: string[] = [];
          for (const att of attachments) {
            if (!att) continue;
            const storedName = String(att.storedName || "");
            const absPath = storedName ? resolveUploadedFileSafe(storedName) : null;
            const modeLabel = att.mode === "read" ? "قراءة وتحليل فقط" : "قراءة وتحليل وتعديل";
            let detail = `- ملف: "${att.name || storedName}" | النوع: ${att.mimeType || "غير محدد"} | الحجم: ${att.size ?? 0} بايت | المسار: ${att.relativePath || `.midad-uploads/${storedName}`} | الوضع المطلوب: ${modeLabel}`;

            if (absPath && fs.existsSync(absPath)) {
              const stat = fs.statSync(absPath);
              const resolvedMime = inferMimeType(absPath, att.mimeType);
              const isGeminiMultimodal =
                resolvedMime.startsWith("image/") ||
                resolvedMime.startsWith("audio/") ||
                resolvedMime.startsWith("video/") ||
                resolvedMime === "application/pdf";

              if (isGeminiMultimodal) {
                try {
                  if (stat.size <= 16 * 1024 * 1024) {
                    const data = fs.readFileSync(absPath).toString("base64");
                    parts.push({
                      inlineData: {
                        mimeType: resolvedMime.split(";")[0],
                        data,
                      },
                    });
                  } else {
                    let cached = geminiUploadedFilesCache.get(absPath);
                    if (!cached) {
                      const uploaded = await ai.files.upload({
                        file: absPath,
                        config: {
                          mimeType: resolvedMime.split(";")[0],
                          displayName: att.name || storedName,
                        },
                      });
                      let fileObj: any = uploaded;
                      let attempts = 0;
                      while (fileObj?.state === "PROCESSING" && fileObj?.name && attempts < 20) {
                        await new Promise((r) => setTimeout(r, 1500));
                        fileObj = await ai.files.get({ name: fileObj.name });
                        attempts += 1;
                      }
                      if (fileObj?.uri) {
                        cached = {
                          uri: fileObj.uri,
                          mimeType: fileObj.mimeType || resolvedMime.split(";")[0],
                        };
                        geminiUploadedFilesCache.set(absPath, cached);
                      }
                    }
                    if (cached) {
                      parts.push({
                        fileData: {
                          fileUri: cached.uri,
                          mimeType: cached.mimeType,
                        },
                      });
                    }
                  }
                } catch (uploadErr: any) {
                  detail += `\n  [تنبيه إرفاق الوسائط: ${uploadErr?.message || "تعذر الإرفاق الثنائي المباشر"}]`;
                }
              } else if (att.isText !== false && stat.size > 0) {
                try {
                  const maxRead = Math.min(stat.size, 900_000);
                  const buf = Buffer.alloc(maxRead);
                  const fd = fs.openSync(absPath, "r");
                  try {
                    fs.readSync(fd, buf, 0, maxRead, 0);
                  } finally {
                    fs.closeSync(fd);
                  }
                  if (!buf.subarray(0, Math.min(8192, buf.length)).includes(0)) {
                    const textBody = buf.toString("utf8");
                    detail += `\n  [محتوى الملف${stat.size > maxRead ? ` (أول ${maxRead} بايت من أصل ${stat.size} بايت)` : ""}]:\n\`\`\`\n${textBody}\n\`\`\``;
                  }
                } catch {
                  // ignore read error
                }
              }
            } else if (typeof att.textContent === "string" && att.textContent) {
              detail += `\n  [محتوى الملف]:\n\`\`\`\n${att.textContent}\n\`\`\``;
            }
            summaries.push(detail);
          }

          if (summaries.length > 0) {
            combinedText = `${combinedText}\n\n=== الملفات المرفقة من المستخدم ===\n${summaries.join("\n\n")}\n\n[تعليمات التعامل مع الملفات المرفقة: حلّل الملفات بدقة كاملة؛ وإذا طلب المستخدم التعديل قدّم التعديل الكامل واضحاً أو نفّذه مباشرة إن توفرت لديك أدوات التحرير].`;
          }
        }

        parts.unshift({ text: combinedText });
        contents.push({
          role: m.role === "assistant" ? "model" : "user",
          parts,
        });
      }
      return contents;
    }

    // Pass 1: Try requested + fallback Gemini models (with native Google Search grounding if enabled)
    for (const keyEntry of candidateKeys) {
      for (const currentModel of modelsToTry) {
        try {
          const ai = createGeminiClient(keyEntry.key);
          const geminiConfig = buildGeminiConfig(currentModel, baseSystemInstruction, config, true);
          const baseContents = await buildGeminiContentsWithAttachments(ai, nonSystem);

          console.log(`[Generate] Attempting with model: ${currentModel} (${keyEntry.source}), webSearch=${!!config?.enableWebSearch}, deepThinking=${!!config?.enableDeepThinking}`);
          let response = await ai.models.generateContent({
            model: currentModel,
            contents: baseContents,
            config: geminiConfig,
          });

          if (!response.candidates?.[0]) throw new Error("Gemini returned no results.");

          const extracted = extractGeminiMetadata(response);
          let combinedContent = extracted.content || (extracted.thinking || "");
          let combinedThinking = extracted.content ? extracted.thinking : undefined;
          if (!combinedContent) throw new Error("Gemini returned empty answer content.");
          let finalSources = extracted.sources;
          let finalQueries = extracted.searchQueries;

          let contPass = 0;
          let finishReason = String(response.candidates?.[0]?.finishReason || "");
          while (finishReason === "MAX_TOKENS" && config?.responseMimeType !== "application/json" && contPass < 3) {
            contPass++;
            const contContents = [
              ...baseContents,
              { role: "model", parts: [{ text: combinedContent }] },
              { role: "user", parts: [{ text: "أكمل رسالتك مباشرة من آخر كلمة توقفت عندها تماماً دون إعادة أو مقدمة." }] },
            ];
            const contResp = await ai.models.generateContent({
              model: currentModel,
              contents: contContents,
              config: geminiConfig,
            }).catch(() => null);
            if (!contResp?.candidates?.[0]) break;
            const contExt = extractGeminiMetadata(contResp);
            const contPiece = contExt.content || (contExt.thinking || "");
            if (!contPiece.trim()) break;
            combinedContent = mergeContinuedText(combinedContent, contPiece);
            finishReason = String(contResp.candidates?.[0]?.finishReason || "");
          }

          if (config?.enableWebSearch && (!finalSources || finalSources.length === 0)) {
            const lastUserText = String(nonSystem[nonSystem.length - 1]?.content || "");
            const liveSearch = await performWebSearch(lastUserText);
            if (liveSearch.results.length > 0) {
              finalSources = liveSearch.results;
              finalQueries = [liveSearch.query];
            }
          }

          return res.json({
            content: combinedContent,
            thinking: combinedThinking,
            sources: finalSources,
            searchQueries: finalQueries,
            model: currentModel,
            authSource: keyEntry.source,
          });
        } catch (e: any) {
          console.warn(`[Generate] Model ${currentModel} (${keyEntry.source}) failed, trying next:`, e?.message || e);
          lastError = e;
        }
      }
    }

    // Pass 2: If enableWebSearch failed due to googleSearch tool quota/restriction, run live server web search + Gemini text models
    if (!config?.disableAutoFallback && config?.enableWebSearch && config?.responseMimeType !== "application/json") {
      try {
        const lastUserText = String(nonSystem[nonSystem.length - 1]?.content || "");
        const liveSearch = await performWebSearch(lastUserText);
        const augmentedSystem = appendWebSearchToGeminiSystem(
          baseSystemInstruction,
          liveSearch.query || lastUserText.slice(0, 100),
          liveSearch.results
        );

        for (const keyEntry of candidateKeys) {
          const ai = createGeminiClient(keyEntry.key);
          for (const currentModel of modelsToTry) {
            try {
              const geminiConfig = buildGeminiConfig(currentModel, augmentedSystem, config, false);
              const fallbackContents = await buildGeminiContentsWithAttachments(ai, nonSystem);
              console.log(`[Generate-LiveSearchFallback] Attempting with model: ${currentModel} (${keyEntry.source}), sources=${liveSearch.results.length}`);
              const response = await ai.models.generateContent({
                model: currentModel,
                contents: fallbackContents,
                config: geminiConfig,
              });
              if (!response.candidates?.[0]) continue;
              const extracted = extractGeminiMetadata(response);
              let combinedContent = extracted.content || (extracted.thinking || "");
              const combinedThinking = extracted.content ? extracted.thinking : undefined;
              if (!combinedContent) continue;

              let contPass = 0;
              let finishReason = String(response.candidates?.[0]?.finishReason || "");
              while (finishReason === "MAX_TOKENS" && contPass < 3) {
                contPass++;
                const contContents = [
                  ...fallbackContents,
                  { role: "model", parts: [{ text: combinedContent }] },
                  { role: "user", parts: [{ text: "أكمل رسالتك مباشرة من آخر كلمة توقفت عندها تماماً دون إعادة أو مقدمة." }] },
                ];
                const contResp = await ai.models.generateContent({
                  model: currentModel,
                  contents: contContents,
                  config: geminiConfig,
                }).catch(() => null);
                if (!contResp?.candidates?.[0]) break;
                const contExt = extractGeminiMetadata(contResp);
                const contPiece = contExt.content || (contExt.thinking || "");
                if (!contPiece.trim()) break;
                combinedContent = mergeContinuedText(combinedContent, contPiece);
                finishReason = String(contResp.candidates?.[0]?.finishReason || "");
              }

              return res.json({
                content: combinedContent,
                thinking: combinedThinking,
                sources: liveSearch.results.length > 0 ? liveSearch.results : undefined,
                searchQueries: liveSearch.query ? [liveSearch.query] : undefined,
                model: currentModel,
                authSource: keyEntry.source,
              });
            } catch (fallbackErr: any) {
              console.warn(`[Generate-LiveSearchFallback] Model ${currentModel} (${keyEntry.source}) failed:`, fallbackErr?.message || fallbackErr);
              lastError = fallbackErr;
            }
          }
        }
      } catch (searchErr) {
        console.warn("[Generate-LiveSearchFallback] Search failed:", searchErr);
      }
    }

    const hasManualGeminiKey = Boolean(getEnvKey(apiKey) || getEnvKey(extractBearerToken(req.headers.authorization)));
    if (!hasManualGeminiKey) {
      const keylessMsgs = buildTextMessagesWithAttachments(safeMessages);
      const keylessRes = await callKeylessPublicChat({
        requestedProvider: "gemini",
        requestedModel,
        messages: keylessMsgs,
        temperature: config?.temperature,
        max_tokens: config?.maxOutputTokens,
        response_format: config?.responseMimeType === "application/json" ? { type: "json_object" } : undefined,
        enableWebSearch: !!config?.enableWebSearch,
        enableDeepThinking: !!config?.enableDeepThinking,
      });
      if (keylessRes.ok) {
        return res.json({
          content: keylessRes.data?.choices?.[0]?.message?.content || "",
          thinking: keylessRes.thinking,
          sources: keylessRes.sources,
          searchQueries: keylessRes.searchQueries,
          model: `${requestedModel} (public)`,
          authSource: "public",
        });
      }
    }

    const errMsg = extractErrorMessage(lastError, "Failed to generate content");
    const isExplicitKeyAuthErr = /API key not valid|API_KEY_INVALID|permission denied|unauthenticated|401|403/i.test(errMsg);
    res.status(isExplicitKeyAuthErr ? 401 : 500).json({ error: errMsg });
  });

  // Gemini Text Stream Endpoint (supports in-app key, env key, and Bearer public keyless SSE fallback)
  app.post("/api/gemini/stream", async (req, res) => {
    const { apiKey, model, messages, config } = req.body;
    const candidateKeys = getCandidateGeminiKeys(apiKey, req.headers.authorization);
    const requestedModel = normalizeGeminiModel(model, "text");
    const safeMessages = Array.isArray(messages) ? messages : [{ role: "user", content: String(req.body.prompt || "") }];

    // Keyless Bearer public SSE stream when user placed no key in app or env
    if (candidateKeys.length === 0) {
      const keylessMsgs = buildTextMessagesWithAttachments(safeMessages);
      const keylessRes = await callKeylessPublicChat({
        requestedProvider: "gemini",
        requestedModel,
        messages: keylessMsgs,
        temperature: config?.temperature,
        max_tokens: config?.maxOutputTokens,
        response_format: config?.responseMimeType === "application/json" ? { type: "json_object" } : undefined,
        enableWebSearch: !!config?.enableWebSearch,
        enableDeepThinking: !!config?.enableDeepThinking,
      });
      if (!keylessRes.ok) {
        return res.status(keylessRes.status || 503).json({
          error: keylessRes.data?.error?.message || "تعذر فتح البث عبر البوابة العامة مؤقتاً.",
        });
      }
      res.setHeader("Content-Type", "text/event-stream");
      res.setHeader("Cache-Control", "no-cache");
      res.setHeader("Connection", "keep-alive");
      if (keylessRes.thinking) {
        res.write(`data: ${JSON.stringify({ thinking: keylessRes.thinking })}\n\n`);
      }
      const content = String(keylessRes.data?.choices?.[0]?.message?.content || "");
      const chunkSize = 180;
      for (let i = 0; i < content.length; i += chunkSize) {
        res.write(`data: ${JSON.stringify({ text: content.slice(i, i + chunkSize) })}\n\n`);
      }
      res.write(
        `data: ${JSON.stringify({
          ...(keylessRes.sources ? { sources: keylessRes.sources } : {}),
          ...(keylessRes.searchQueries ? { searchQueries: keylessRes.searchQueries } : {}),
          model: `${requestedModel} (public)`,
          authSource: "public",
        })}\n\n`
      );
      res.write("data: [DONE]\n\n");
      res.end();
      return;
    }

    const modelsToTry = config?.disableAutoFallback
      ? [requestedModel]
      : Array.from(new Set([requestedModel, ...ACTIVE_GEMINI_TEXT_MODELS]));

    let lastError: any = null;
    const baseSystemInstruction =
      safeMessages
        .filter((m: any) => m.role === "system")
        .map((m: any) => m.content)
        .join("\n\n") || config?.systemInstruction;

    const nonSystem = safeMessages.filter((m: any) => m.role !== "system");
    if (nonSystem.length === 0) {
      nonSystem.push({ role: "user", content: "مرحباً" });
    }

    const streamUploadedFilesCache = new Map<string, { uri: string; mimeType: string }>();

    const buildStreamGeminiContents = async (ai: GoogleGenAI, rawMessages: any[]) => {
      const contents: any[] = [];
      for (const m of rawMessages) {
        const parts: any[] = [];
        const baseText = typeof m.content === "string" ? m.content : JSON.stringify(m.content);
        const attachments = Array.isArray(m.attachments) ? m.attachments : [];
        let combinedText = baseText;

        if (attachments.length > 0) {
          const summaries: string[] = [];
          for (const att of attachments) {
            if (!att) continue;
            const storedName = String(att.storedName || "");
            const absPath = storedName ? resolveUploadedFileSafe(storedName) : null;
            const modeLabel = att.mode === "read" ? "قراءة وتحليل فقط" : "قراءة وتحليل وتعديل";
            let detail = `- ملف: "${att.name || storedName}" | النوع: ${att.mimeType || "غير محدد"} | الحجم: ${att.size ?? 0} بايت | المسار: ${att.relativePath || `.midad-uploads/${storedName}`} | الوضع المطلوب: ${modeLabel}`;

            if (absPath && fs.existsSync(absPath)) {
              const stat = fs.statSync(absPath);
              const resolvedMime = inferMimeType(absPath, att.mimeType);
              const isGeminiMultimodal =
                resolvedMime.startsWith("image/") ||
                resolvedMime.startsWith("audio/") ||
                resolvedMime.startsWith("video/") ||
                resolvedMime === "application/pdf";

              if (isGeminiMultimodal) {
                try {
                  if (stat.size <= 16 * 1024 * 1024) {
                    const data = fs.readFileSync(absPath).toString("base64");
                    parts.push({
                      inlineData: {
                        mimeType: resolvedMime.split(";")[0],
                        data,
                      },
                    });
                  } else {
                    let cached = streamUploadedFilesCache.get(absPath);
                    if (!cached) {
                      const uploaded = await ai.files.upload({
                        file: absPath,
                        config: {
                          mimeType: resolvedMime.split(";")[0],
                          displayName: att.name || storedName,
                        },
                      });
                      let fileObj: any = uploaded;
                      let attempts = 0;
                      while (fileObj?.state === "PROCESSING" && fileObj?.name && attempts < 20) {
                        await new Promise((r) => setTimeout(r, 1500));
                        fileObj = await ai.files.get({ name: fileObj.name });
                        attempts += 1;
                      }
                      if (fileObj?.uri) {
                        cached = {
                          uri: fileObj.uri,
                          mimeType: fileObj.mimeType || resolvedMime.split(";")[0],
                        };
                        streamUploadedFilesCache.set(absPath, cached);
                      }
                    }
                    if (cached) {
                      parts.push({
                        fileData: {
                          fileUri: cached.uri,
                          mimeType: cached.mimeType,
                        },
                      });
                    }
                  }
                } catch (uploadErr: any) {
                  detail += `\n  [تنبيه إرفاق الوسائط: ${uploadErr?.message || "تعذر الإرفاق الثنائي المباشر"}]`;
                }
              } else if (att.isText !== false && stat.size > 0) {
                try {
                  const maxRead = Math.min(stat.size, 900_000);
                  const buf = Buffer.alloc(maxRead);
                  const fd = fs.openSync(absPath, "r");
                  try {
                    fs.readSync(fd, buf, 0, maxRead, 0);
                  } finally {
                    fs.closeSync(fd);
                  }
                  if (!buf.subarray(0, Math.min(8192, buf.length)).includes(0)) {
                    const textBody = buf.toString("utf8");
                    detail += `\n  [محتوى الملف${stat.size > maxRead ? ` (أول ${maxRead} بايت من أصل ${stat.size} بايت)` : ""}]:\n\`\`\`\n${textBody}\n\`\`\``;
                  }
                } catch {
                  // ignore read error
                }
              }
            } else if (typeof att.textContent === "string" && att.textContent) {
              detail += `\n  [محتوى الملف]:\n\`\`\`\n${att.textContent}\n\`\`\``;
            }
            summaries.push(detail);
          }

          if (summaries.length > 0) {
            combinedText = `${combinedText}\n\n=== الملفات المرفقة من المستخدم ===\n${summaries.join("\n\n")}\n\n[تعليمات التعامل مع الملفات المرفقة: حلّل الملفات بدقة كاملة؛ وإذا طلب المستخدم التعديل قدّم التعديل الكامل واضحاً أو نفّذه مباشرة إن توفرت لديك أدوات التحرير].`;
          }
        }

        parts.unshift({ text: combinedText });
        contents.push({
          role: m.role === "assistant" ? "model" : "user",
          parts,
        });
      }
      return contents;
    };

    const streamGeminiRun = async (
      keyToUse: string,
      currentModel: string,
      systemInstruction: string | undefined,
      useNativeGoogleSearch: boolean,
      fallbackSources: WebSearchResult[] = [],
      fallbackQuery: string = ""
    ): Promise<boolean> => {
      const ai = createGeminiClient(keyToUse);
      const geminiConfig = buildGeminiConfig(currentModel, systemInstruction, config, useNativeGoogleSearch);
      const streamContents = await buildStreamGeminiContents(ai, nonSystem);

      console.log(`[Stream] Attempting with model: ${currentModel}, webSearch=${!!config?.enableWebSearch}, nativeSearch=${useNativeGoogleSearch}, deepThinking=${!!config?.enableDeepThinking}`);
      const responseStream = await ai.models.generateContentStream({
        model: currentModel,
        contents: streamContents,
        config: geminiConfig,
      });

      const collectedSources: WebSearchResult[] = [...fallbackSources];
      const seenSourceUrls = new Set<string>(fallbackSources.map((s) => s.url));
      const collectedQueries = new Set<string>(fallbackQuery ? [fallbackQuery] : []);

      let streamedAnswer = "";
      let lastFinishReason = "";
      for await (const chunk of responseStream) {
        if (!res.headersSent) {
          res.setHeader("Content-Type", "text/event-stream");
          res.setHeader("Cache-Control", "no-cache");
          res.setHeader("Connection", "keep-alive");
        }

        const candidate = chunk?.candidates?.[0];
        if (candidate?.finishReason) {
          lastFinishReason = String(candidate.finishReason);
        }
        const parts = candidate?.content?.parts || [];

        if (parts.length > 0) {
          for (const part of parts) {
            if (!part?.text) continue;
            if (part.thought) {
              res.write(`data: ${JSON.stringify({ thinking: part.text })}\n\n`);
            } else {
              streamedAnswer += part.text;
              res.write(`data: ${JSON.stringify({ text: part.text })}\n\n`);
            }
          }
        } else if (chunk?.text) {
          streamedAnswer += chunk.text;
          res.write(`data: ${JSON.stringify({ text: chunk.text })}\n\n`);
        }

        const gChunks = candidate?.groundingMetadata?.groundingChunks;
        if (Array.isArray(gChunks)) {
          for (const gc of gChunks) {
            const uri = gc?.web?.uri;
            if (uri && !seenSourceUrls.has(uri)) {
              seenSourceUrls.add(uri);
              collectedSources.push({ title: gc?.web?.title || uri, url: uri, snippet: "" });
            }
          }
        }

        const queries = candidate?.groundingMetadata?.webSearchQueries;
        if (Array.isArray(queries)) {
          queries.forEach((q: string) => q && collectedQueries.add(q));
        }
      }

      if (!res.headersSent) {
        throw new Error("Stream ended without receiving any chunks");
      }

      let streamContPass = 0;
      while (
        lastFinishReason === "MAX_TOKENS" &&
        streamedAnswer.trim() &&
        config?.responseMimeType !== "application/json" &&
        !res.destroyed &&
        streamContPass < 3
      ) {
        streamContPass++;
        try {
          const contStream = await ai.models.generateContentStream({
            model: currentModel,
            contents: [
              ...streamContents,
              { role: "model", parts: [{ text: streamedAnswer }] },
              { role: "user", parts: [{ text: "أكمل رسالتك مباشرة من آخر كلمة توقفت عندها تماماً دون إعادة أو مقدمة." }] },
            ],
            config: geminiConfig,
          });
          let contPiece = "";
          lastFinishReason = "";
          for await (const cChunk of contStream) {
            const cCand = cChunk?.candidates?.[0];
            if (cCand?.finishReason) lastFinishReason = String(cCand.finishReason);
            const cParts = cCand?.content?.parts || [];
            if (cParts.length > 0) {
              for (const part of cParts) {
                if (!part?.text) continue;
                if (!part.thought) {
                  contPiece += part.text;
                  streamedAnswer += part.text;
                  res.write(`data: ${JSON.stringify({ text: part.text })}\n\n`);
                }
              }
            } else if (cChunk?.text) {
              contPiece += cChunk.text;
              streamedAnswer += cChunk.text;
              res.write(`data: ${JSON.stringify({ text: cChunk.text })}\n\n`);
            }
          }
          if (!contPiece.trim()) break;
        } catch {
          break;
        }
      }

      if (config?.enableWebSearch && collectedSources.length === 0 && config?.responseMimeType !== "application/json") {
        try {
          const lastUserText = String(nonSystem[nonSystem.length - 1]?.content || "");
          if (lastUserText.trim()) {
            const liveSearch = await performWebSearch(lastUserText);
            if (liveSearch.results.length > 0) {
              for (const s of liveSearch.results) {
                if (!seenSourceUrls.has(s.url)) {
                  seenSourceUrls.add(s.url);
                  collectedSources.push(s);
                }
              }
              if (liveSearch.query) collectedQueries.add(liveSearch.query);
            }
          }
        } catch (err) {
          console.warn("[Stream-WebSearchFallback] Error:", (err as any)?.message || err);
        }
      }

      if (collectedSources.length > 0 || collectedQueries.size > 0) {
        res.write(
          `data: ${JSON.stringify({
            sources: collectedSources.length > 0 ? collectedSources : undefined,
            searchQueries: collectedQueries.size > 0 ? Array.from(collectedQueries) : undefined,
            model: currentModel,
          })}\n\n`
        );
      } else {
        res.write(`data: ${JSON.stringify({ model: currentModel })}\n\n`);
      }

      res.write("data: [DONE]\n\n");
      res.end();
      return true;
    };

    for (const keyEntry of candidateKeys) {
      for (const currentModel of modelsToTry) {
        try {
          if (await streamGeminiRun(keyEntry.key, currentModel, baseSystemInstruction, true)) {
            return;
          }
        } catch (e: any) {
          console.warn(`[Stream] Model ${currentModel} (${keyEntry.source}) failed, trying next:`, e?.message || e);
          lastError = e;
          if (res.headersSent) {
            res.write(`data: ${JSON.stringify({ error: extractErrorMessage(e, "Stream failed") })}\n\n`);
            res.end();
            return;
          }
        }
      }
    }

    if (!config?.disableAutoFallback && config?.enableWebSearch && config?.responseMimeType !== "application/json") {
      try {
        const lastUserText = String(nonSystem[nonSystem.length - 1]?.content || "");
        const liveSearch = await performWebSearch(lastUserText);
        const augmentedSystem = appendWebSearchToGeminiSystem(
          baseSystemInstruction,
          liveSearch.query || lastUserText.slice(0, 100),
          liveSearch.results
        );
        for (const keyEntry of candidateKeys) {
          for (const currentModel of modelsToTry) {
            try {
              if (await streamGeminiRun(keyEntry.key, currentModel, augmentedSystem, false, liveSearch.results, liveSearch.query)) {
                return;
              }
            } catch (fallbackErr: any) {
              console.warn(`[Stream-LiveSearchFallback] Model ${currentModel} (${keyEntry.source}) failed:`, fallbackErr?.message || fallbackErr);
              lastError = fallbackErr;
              if (res.headersSent) {
                res.write(`data: ${JSON.stringify({ error: extractErrorMessage(fallbackErr, "Stream failed") })}\n\n`);
                res.end();
                return;
              }
            }
          }
        }
      } catch (searchErr) {
        console.warn("[Stream-LiveSearchFallback] Search failed:", searchErr);
      }
    }

    const hasManualGeminiKey = Boolean(getEnvKey(apiKey) || getEnvKey(extractBearerToken(req.headers.authorization)));
    if (!res.headersSent && !hasManualGeminiKey) {
      const keylessMsgs = buildTextMessagesWithAttachments(safeMessages);
      const keylessRes = await callKeylessPublicChat({
        requestedProvider: "gemini",
        requestedModel,
        messages: keylessMsgs,
        temperature: config?.temperature,
        max_tokens: config?.maxOutputTokens,
        response_format: config?.responseMimeType === "application/json" ? { type: "json_object" } : undefined,
        enableWebSearch: !!config?.enableWebSearch,
        enableDeepThinking: !!config?.enableDeepThinking,
      });
      if (keylessRes.ok) {
        res.setHeader("Content-Type", "text/event-stream");
        res.setHeader("Cache-Control", "no-cache");
        res.setHeader("Connection", "keep-alive");
        if (keylessRes.thinking) {
          res.write(`data: ${JSON.stringify({ thinking: keylessRes.thinking })}\n\n`);
        }
        const content = String(keylessRes.data?.choices?.[0]?.message?.content || "");
        const chunkSize = 180;
        for (let i = 0; i < content.length; i += chunkSize) {
          res.write(`data: ${JSON.stringify({ text: content.slice(i, i + chunkSize) })}\n\n`);
        }
        res.write(
          `data: ${JSON.stringify({
            ...(keylessRes.sources ? { sources: keylessRes.sources } : {}),
            ...(keylessRes.searchQueries ? { searchQueries: keylessRes.searchQueries } : {}),
            model: `${requestedModel} (public)`,
            authSource: "public",
          })}\n\n`
        );
        res.write("data: [DONE]\n\n");
        res.end();
        return;
      }
    }

    const errMsg = extractErrorMessage(lastError, "Stream failed");
    const isExplicitKeyAuthErr = /API key not valid|API_KEY_INVALID|permission denied|unauthenticated|401|403/i.test(errMsg);
    if (!res.headersSent) {
      return res.status(isExplicitKeyAuthErr ? 401 : 500).json({ error: errMsg });
    }
    res.write(`data: ${JSON.stringify({ error: errMsg })}\n\n`);
    res.end();
  });

  // Gemini Image Generation Endpoint
  app.post("/api/gemini/image", async (req, res) => {
    const { apiKey, prompt, config } = req.body;
    const candidateKeys = getCandidateGeminiKeys(apiKey, req.headers.authorization);
    const finalKey = candidateKeys[0]?.key;
    console.log("Gemini image generation attempt, finalKey present:", !!finalKey);

    let enhancedPrompt = prompt;
    let arabicSummary = "";

    const promptEngineeringInstruction = `You are an expert visual prompt engineer.
Your task is to transform the user description (Arabic or English) into an exceptionally detailed, artistic, and evocative English visual prompt.
Focus on composition, sacred atmosphere, lighting, artistic styles like oil painting, watercolor, dynamic Islamic geometric patterns, or photorealistic sacred art.
Do not include any human faces, living creatures, bodies, or text.
Keep it elegant, concise, and under 70 words.
Output ONLY the English prompt, no conversational filler.`;

    const arabicSummaryInstruction = `أنت خبير في صياغة العناوين الفنية والجمالية.
حول هذا الوصف الفني إلى عنوان قصير وجذاب ومكثف باللغة العربية يصف اللوحة الروحانية.
يجب ألا يتجاوز العنوان 5 كلمات. أعد العنوان فقط بدون أي مقدمات أو علامات تنصيص.`;

    if (finalKey) {
      const ai = createGeminiClient(finalKey);

      for (const textModel of ACTIVE_GEMINI_TEXT_MODELS) {
        try {
          console.log(`[ImageGen-Prompt] Enhancing prompt with: ${textModel}`);
          const response = await ai.models.generateContent({
            model: textModel,
            contents: [{ role: "user", parts: [{ text: `${promptEngineeringInstruction}\n\nUser description: ${prompt}` }] }],
          });
          if (response.text) {
            enhancedPrompt = response.text.trim().replace(/^(Prompt:|Here is your prompt:)\s*/i, "");
            break;
          }
        } catch (err: any) {
          console.warn(`[ImageGen-Prompt] Failed with ${textModel}:`, err?.message || err);
        }
      }

      for (const textModel of ACTIVE_GEMINI_TEXT_MODELS) {
        try {
          console.log(`[ImageGen-Summary] Generating Arabic title with: ${textModel}`);
          const response = await ai.models.generateContent({
            model: textModel,
            contents: [{ role: "user", parts: [{ text: `${arabicSummaryInstruction}\n\nOriginal Description: ${prompt}\n\nEnhanced Prompt: ${enhancedPrompt}` }] }],
          });
          if (response.text) {
            arabicSummary = response.text.trim().replace(/["'']/g, "");
            break;
          }
        } catch (err: any) {
          console.warn(`[ImageGen-Summary] Failed with ${textModel}:`, err?.message || err);
        }
      }
    }

    if (!arabicSummary) {
      arabicSummary = (prompt || "").substring(0, 30);
    }

    const safetyKeywords = ", no text, no letters, no human faces, no living beings, no animals, safe peaceful spiritual islamic art representation, high quality, 4k";
    let finalVisualPrompt = enhancedPrompt || prompt || "Peaceful Islamic geometric art";
    if (!finalVisualPrompt.toLowerCase().includes("no text")) {
      finalVisualPrompt += safetyKeywords;
    }
    if (finalVisualPrompt.length > 500) {
      finalVisualPrompt = finalVisualPrompt.substring(0, 500);
    }

    if (finalKey) {
      const ai = createGeminiClient(finalKey);
      const requestedImageModel = config?.model ? String(config.model).trim() : null;
      const imageModels = requestedImageModel
        ? [requestedImageModel, ...ACTIVE_GEMINI_IMAGE_MODELS.filter((m) => m !== requestedImageModel)]
        : ACTIVE_GEMINI_IMAGE_MODELS;

      for (const currentModel of imageModels) {
        try {
          console.log(`[ImageGen-Render] Attempting generation with model: ${currentModel}`);
          if (currentModel.startsWith("imagen-")) {
            const imgResp: any = await ai.models.generateImages({
              model: currentModel,
              prompt: finalVisualPrompt,
              config: {
                numberOfImages: 1,
                aspectRatio: config?.aspectRatio || "1:1",
              },
            });
            const bytes = imgResp?.generatedImages?.[0]?.image?.imageBytes;
            if (bytes) {
              console.log(`[ImageGen-Render] Success with Imagen model: ${currentModel}`);
              return res.json({
                data: `data:image/png;base64,${bytes}`,
                enhancedPrompt: finalVisualPrompt,
                arabicSummary,
                modelUsed: currentModel,
              });
            }
            throw new Error(`لم يتم استلام بيانات صورة صالحة من ${currentModel}`);
          }

          const response = await ai.models.generateContent({
            model: currentModel,
            contents: [{ role: "user", parts: [{ text: finalVisualPrompt }] }],
            config: {
              imageConfig: {
                aspectRatio: config?.aspectRatio || "1:1",
              },
            },
          });

          const part = response.candidates?.[0]?.content?.parts?.find((p) => p.inlineData);
          if (part?.inlineData?.data) {
            console.log(`[ImageGen-Render] Success with model: ${currentModel}`);
            return res.json({
              data: `data:image/png;base64,${part.inlineData.data}`,
              enhancedPrompt: finalVisualPrompt,
              arabicSummary,
              modelUsed: currentModel,
            });
          }
          throw new Error(`لم يتم استلام بيانات صورة صالحة من ${currentModel}`);
        } catch (err: any) {
          console.warn(`[ImageGen-Render] Model ${currentModel} failed:`, err?.message || err);
        }
      }
    }

    // Fallback to Pollinations (keyed gen.pollinations.ai if key exists, else keyless image.pollinations.ai)
    try {
      const seed = Math.floor(Math.random() * 1000000);
      const width = config?.aspectRatio === "16:9" ? 1024 : config?.aspectRatio === "9:16" ? 576 : 1024;
      const height = config?.aspectRatio === "16:9" ? 576 : config?.aspectRatio === "9:16" ? 1024 : 1024;
      const cleanPrompt = finalVisualPrompt.replace(/[^a-zA-Z0-9\s,.-]/g, "") || "Peaceful spiritual Islamic geometric art, warm golden light";
      const encodedPrompt = encodeURIComponent(cleanPrompt);
      const { key: polKey, source: polSource } = resolveProviderApiKey("pollinations", (req.body as any)?.pollinationsApiKey);

      if (polKey) {
        const genUrl = `https://gen.pollinations.ai/image/${encodedPrompt}?model=flux&width=${width}&height=${height}&seed=${seed}&nologo=true&enhance=true`;
        const genResp = await fetch(genUrl, {
          headers: { Authorization: `Bearer ${polKey}` },
          signal: AbortSignal.timeout(25000),
        });
        if (genResp.ok) {
          const ct = genResp.headers.get("content-type") || "image/jpeg";
          const b64 = Buffer.from(await genResp.arrayBuffer()).toString("base64");
          return res.json({
            data: `data:${ct};base64,${b64}`,
            enhancedPrompt: finalVisualPrompt,
            arabicSummary,
            modelUsed: "Pollinations Flux (gen API)",
            authSource: polSource,
          });
        }
      }

      const pollinationUrl = `https://image.pollinations.ai/prompt/${encodedPrompt}?width=${width}&height=${height}&model=flux&seed=${seed}&nologo=true&enhance=true`;
      return res.json({
        data: pollinationUrl,
        enhancedPrompt: finalVisualPrompt,
        arabicSummary,
        modelUsed: "Pollinations Flux (public)",
        authSource: "public",
      });
    } catch (fallbackErr: any) {
      return res.status(500).json({ error: fallbackErr?.message || "فشل توليد الصورة" });
    }
  });

  // Pollinations Image Generation Endpoint (supports in-app key, env POLLINATIONS_API_KEY, and keyless Bearer public)
  app.post("/api/pollinations/image", async (req, res) => {
    const { apiKey, prompt, model = "flux", width = 1024, height = 1024, seed } = req.body || {};
    const cleanPrompt = String(prompt || "").trim();
    if (!cleanPrompt) {
      return res.status(400).json({ error: "وصف الصورة مطلوب." });
    }

    const { key: finalKey, source: authSource } = resolveProviderApiKey("pollinations", apiKey, req.headers.authorization);
    const chosenSeed = Number(seed) || Math.floor(Math.random() * 1000000);
    const w = Math.min(2048, Math.max(256, Number(width) || 1024));
    const h = Math.min(2048, Math.max(256, Number(height) || 1024));
    const requestedModel = String(model || "flux").trim().split(":")[0] || "flux";
    const encodedPrompt = encodeURIComponent(cleanPrompt);

    if (finalKey) {
      try {
        const genUrl = `https://gen.pollinations.ai/image/${encodedPrompt}?model=${encodeURIComponent(requestedModel)}&width=${w}&height=${h}&seed=${chosenSeed}&nologo=true&enhance=true`;
        const resp = await fetch(genUrl, {
          headers: { Authorization: `Bearer ${finalKey}` },
          signal: AbortSignal.timeout(30000),
        });
        if (!resp.ok) {
          const errTxt = await resp.text().catch(() => "");
          return res.status(resp.status).json({
            error: errTxt || `خطأ من Pollinations (${resp.status})`,
            authSource,
          });
        }
        const ct = resp.headers.get("content-type") || "image/jpeg";
        const b64 = Buffer.from(await resp.arrayBuffer()).toString("base64");
        return res.json({
          data: `data:${ct};base64,${b64}`,
          modelUsed: requestedModel,
          authSource,
        });
      } catch (err: any) {
        return res.status(502).json({ error: err?.message || "تعذر الاتصال بـ gen.pollinations.ai" });
      }
    }

    // Keyless public mode: image.pollinations.ai (classic models: flux, turbo, sana)
    const classicModel = ["flux", "turbo", "sana"].includes(requestedModel.toLowerCase()) ? requestedModel.toLowerCase() : "flux";
    const classicUrl = `https://image.pollinations.ai/prompt/${encodedPrompt}?width=${w}&height=${h}&model=${encodeURIComponent(classicModel)}&seed=${chosenSeed}&nologo=true&enhance=true`;
    try {
      const resp = await fetch(classicUrl, {
        headers: { Authorization: "Bearer public" },
        signal: AbortSignal.timeout(25000),
      });
      if (resp.ok && (resp.headers.get("content-type") || "").startsWith("image/")) {
        const ct = resp.headers.get("content-type") || "image/jpeg";
        const b64 = Buffer.from(await resp.arrayBuffer()).toString("base64");
        return res.json({
          data: `data:${ct};base64,${b64}`,
          imageUrl: classicUrl,
          modelUsed: `${classicModel} (public)`,
          authSource: "public",
        });
      }
    } catch {
      // Return direct URL fallback if server-side fetch timed out
    }
    return res.json({
      data: classicUrl,
      modelUsed: `${classicModel} (public)`,
      authSource: "public",
    });
  });

  // In-memory TTS model cooldown registry (keyed by API-key tail + model) to avoid repeated 429 quota storms
  const ttsModelCooldownUntil = new Map<string, { until: number; isHardQuota: boolean; message: string }>();

  const parseRetryDelaySeconds = (err: any): number => {
    const raw = typeof err?.message === "string" ? err.message : JSON.stringify(err || "");
    const retryMatch = raw.match(/"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)(ms|s)"/i);
    if (retryMatch) {
      const val = parseFloat(retryMatch[1]);
      return retryMatch[2].toLowerCase() === "ms" ? Math.ceil(val / 1000) : Math.ceil(val);
    }
    const humanMatch = raw.match(/retry in\s+(?:(\d+)h)?(?:(\d+)m)?(\d+(?:\.\d+)?)s/i);
    if (humanMatch) {
      const h = parseInt(humanMatch[1] || "0", 10);
      const m = parseInt(humanMatch[2] || "0", 10);
      const s = Math.ceil(parseFloat(humanMatch[3] || "0"));
      return h * 3600 + m * 60 + s;
    }
    return 0;
  };

  const classifyTtsError = (err: any) => {
    const extracted = extractErrorMessage(err, "Failed to generate speech");
    const rawStr = typeof err?.message === "string" ? err.message : JSON.stringify(err || "");
    const statusCode = Number(err?.status || err?.code || 0);
    const isQuota =
      statusCode === 429 ||
      rawStr.includes("RESOURCE_EXHAUSTED") ||
      rawStr.includes("429") ||
      rawStr.toLowerCase().includes("exceeded your current quota");
    const isDailyQuota =
      isQuota &&
      (rawStr.includes("GenerateRequestsPerDay") ||
        rawStr.includes("free_tier_requests") ||
        rawStr.includes("check your plan and billing details"));
    const isNotFoundOrInvalid =
      statusCode === 404 ||
      statusCode === 400 ||
      rawStr.includes("NOT_FOUND") ||
      rawStr.includes("INVALID_ARGUMENT");
    const parsedRetry = parseRetryDelaySeconds(err);
    const retryAfterSeconds = isDailyQuota
      ? Math.max(parsedRetry || 900, 900)
      : isQuota
        ? Math.max(parsedRetry || 15, 10)
        : 0;

    return {
      status: isQuota ? 429 : statusCode >= 400 && statusCode < 600 ? statusCode : 500,
      isQuota,
      isDailyQuota,
      isNotFoundOrInvalid,
      retryAfterSeconds,
      message: isQuota
        ? "تم استنفاد الحصة المتاحة مؤقتاً لنموذج الصوت المختار. يرجى المحاولة بعد قليل أو اختيار نموذج صوتي آخر من الإعدادات."
        : extracted,
    };
  };

  const splitTtsTextForPublic = (rawText: string, maxLen: number = 175): string[] => {
    const cleaned = rawText
      .replace(/[*_`~#>\[\]]+/g, " ")
      .replace(/https?:\/\/\S+/g, " ")
      .replace(/\s+/g, " ")
      .trim();
    if (!cleaned) return [];
    const sentences = cleaned.split(/(?<=[.?!؟،؛\n])\s+/);
    const chunks: string[] = [];
    let current = "";
    for (const sentence of sentences) {
      const s = sentence.trim();
      if (!s) continue;
      if (current && `${current} ${s}`.length <= maxLen) {
        current = `${current} ${s}`;
      } else if (s.length <= maxLen) {
        if (current) chunks.push(current);
        current = s;
      } else {
        if (current) {
          chunks.push(current);
          current = "";
        }
        const words = s.split(/\s+/);
        let temp = "";
        for (const w of words) {
          if (temp && `${temp} ${w}`.length <= maxLen) {
            temp = `${temp} ${w}`;
          } else if (w.length <= maxLen) {
            if (temp) chunks.push(temp);
            temp = w;
          } else {
            if (temp) {
              chunks.push(temp);
              temp = "";
            }
            for (let idx = 0; idx < w.length; idx += maxLen) {
              chunks.push(w.slice(idx, idx + maxLen));
            }
          }
        }
        if (temp) current = temp;
      }
    }
    if (current) chunks.push(current);
    return chunks;
  };

  const synthesizePublicSpeech = async (
    text: string,
    voiceName?: string
  ): Promise<{ audioData: string; mimeType: string; modelUsed: string; authSource: "public" }> => {
    const subChunks = splitTtsTextForPublic(text, 175);
    if (subChunks.length === 0) {
      throw new Error("لا يوجد نص صالح للقراءة الصوتية.");
    }

    const buffers: Buffer[] = [];
    const seVoice = voiceName && /charon|fenrir|puck/i.test(voiceName) ? "Brian" : "Amy";

    for (const chunk of subChunks) {
      const hasArabic = /[\u0600-\u06FF]/.test(chunk);
      const lang = hasArabic ? "ar" : "en";
      let chunkBuf: Buffer | null = null;

      try {
        const gUrl = `https://translate.google.com/translate_tts?ie=UTF-8&q=${encodeURIComponent(chunk)}&tl=${lang}&client=tw-ob`;
        const gResp = await fetch(gUrl, {
          headers: {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36",
            "Referer": "https://translate.google.com/",
          },
          signal: AbortSignal.timeout(12000),
        });
        if (gResp.ok) {
          const ab = await gResp.arrayBuffer();
          if (ab.byteLength > 100) {
            chunkBuf = Buffer.from(ab);
          }
        }
      } catch (err) {
        console.warn("[PublicTTS-GoogleTranslate] Chunk fetch warning:", (err as any)?.message || err);
      }

      if (!chunkBuf && !hasArabic) {
        try {
          const seUrl = `https://api.streamelements.com/kappa/v2/speech?voice=${encodeURIComponent(seVoice)}&text=${encodeURIComponent(chunk)}`;
          const seResp = await fetch(seUrl, { signal: AbortSignal.timeout(12000) });
          if (seResp.ok) {
            const ab = await seResp.arrayBuffer();
            if (ab.byteLength > 100) {
              chunkBuf = Buffer.from(ab);
            }
          }
        } catch (err) {
          console.warn("[PublicTTS-StreamElements] Chunk fetch warning:", (err as any)?.message || err);
        }
      }

      if (chunkBuf) {
        buffers.push(chunkBuf);
      }
    }

    if (buffers.length === 0) {
      throw new Error("تعذر توليد الصوت عبر البوابة العامة مؤقتاً.");
    }

    return {
      audioData: Buffer.concat(buffers).toString("base64"),
      mimeType: "audio/mpeg",
      modelUsed: "public-tts",
      authSource: "public",
    };
  };

  // Gemini TTS Speech Endpoint (supports in-app key, env key, and Bearer public keyless fallback)
  app.post("/api/gemini/speech", async (req, res) => {
    const { apiKey, model, text, voiceName } = req.body || {};
    if (!text || typeof text !== "string" || !text.trim()) {
      return res.status(400).json({ error: "Speech text is required" });
    }

    const candidateKeys = getCandidateGeminiKeys(apiKey, req.headers.authorization);
    const requestedVoice = String(voiceName || "Kore").trim() || "Kore";

    if (candidateKeys.length > 0) {
      const requestedModel = normalizeGeminiModel(model, "tts");
      const candidateModels = [requestedModel];
      for (const m of [
        "gemini-3.8-flash-lite-tts",
        "gemini-3.8-flash-tts",
        "gemini-3.1-flash-tts-preview",
        "gemini-2.5-flash-preview-tts",
        "gemini-2.5-pro-preview-tts",
      ]) {
        if (!candidateModels.includes(m)) candidateModels.push(m);
      }

      const now = Date.now();
      for (const keyEntry of candidateKeys) {
        const keySig = keyEntry.key.slice(-6);
        const modelsToTry: string[] = [];

        for (const m of candidateModels) {
          const entry = ttsModelCooldownUntil.get(`${keySig}:${m}`);
          if (entry && entry.until > now) {
            continue;
          }
          if (entry && entry.until <= now) {
            ttsModelCooldownUntil.delete(`${keySig}:${m}`);
          }
          modelsToTry.push(m);
        }

        const ai = createGeminiClient(keyEntry.key);
        for (const currentModel of modelsToTry) {
          const voicesToAttempt = ["Puck", "Charon", "Kore", "Fenrir", "Zephyr"].includes(requestedVoice)
            ? [requestedVoice]
            : [requestedVoice, "Kore"];

          for (let vIdx = 0; vIdx < voicesToAttempt.length; vIdx++) {
            const voiceAttempt = voicesToAttempt[vIdx];
            try {
              const response = await ai.models.generateContent({
                model: currentModel,
                contents: [{ role: "user", parts: [{ text }] }],
                config: {
                  responseModalities: [Modality.AUDIO],
                  speechConfig: {
                    voiceConfig: {
                      prebuiltVoiceConfig: { voiceName: voiceAttempt as any },
                    },
                  },
                },
              });

              const parts = response.candidates?.[0]?.content?.parts || [];
              const part = parts.find((p: any) => p?.inlineData?.data);
              if (part?.inlineData?.data) {
                return res.json({
                  audioData: part.inlineData.data,
                  mimeType: part.inlineData.mimeType || "audio/wav",
                  modelUsed: currentModel,
                  authSource: keyEntry.source,
                });
              }
              throw new Error("No audio data received");
            } catch (e: any) {
              const info = classifyTtsError(e);
              const isVoiceArgErr = info.status === 400 || (typeof e?.message === "string" && e.message.includes("INVALID_ARGUMENT"));
              if (isVoiceArgErr && vIdx < voicesToAttempt.length - 1) {
                console.log(`[Speech] ${currentModel} retrying with fallback voice Kore`);
                continue;
              }
              if (info.isQuota) {
                const cooldownMs = Math.min(Math.max(info.retryAfterSeconds, 10), 3600) * 1000;
                ttsModelCooldownUntil.set(`${keySig}:${currentModel}`, {
                  until: Date.now() + cooldownMs,
                  isHardQuota: info.isDailyQuota,
                  message: info.message,
                });
              } else if (info.isNotFoundOrInvalid) {
                ttsModelCooldownUntil.set(`${keySig}:${currentModel}`, {
                  until: Date.now() + 3600 * 1000,
                  isHardQuota: false,
                  message: info.message,
                });
              }
              console.log(`[Speech] ${currentModel} (${keyEntry.source}) skipped (${info.status}${info.isDailyQuota ? " quota" : ""})`);
              break;
            }
          }
        }
      }
    }

    // Keyless Bearer public fallback (or automatic graceful fallback if Gemini keys failed/quota exhausted)
    try {
      const publicAudio = await synthesizePublicSpeech(text, requestedVoice);
      return res.json(publicAudio);
    } catch (publicErr: any) {
      return res.status(500).json({
        error: publicErr?.message || "تعذر توليد الصوت من نماذج Gemini أو القارئ العام.",
        code: 500,
      });
    }
  });

  // Gemini Transcribe Endpoint (supports in-app key, env key, Groq Whisper env, and Bearer public audio fallback)
  app.post("/api/gemini/transcribe", async (req, res) => {
    const { apiKey, base64Audio, mimeType } = req.body || {};
    if (!base64Audio || typeof base64Audio !== "string") {
      return res.status(400).json({ error: "Audio payload is required" });
    }
    const candidateKeys = getCandidateGeminiKeys(apiKey, req.headers.authorization);

    const contents = {
      parts: [
        {
          inlineData: {
            data: base64Audio,
            mimeType: mimeType || "audio/webm",
          },
        },
        {
          text: "قم بتفريغ هذا المقطع الصوتي إلى نص عربي بدقة. أعد النص فقط بدون أي إضافات أو تعليقات.",
        },
      ],
    };

    const transcribeModels = ["gemini-3.5-transcribe", "gemini-4-hydrogen", "gemini-3.1-flash-lite"];
    let lastError: any = null;

    if (candidateKeys.length > 0) {
      for (const keyEntry of candidateKeys) {
        const ai = createGeminiClient(keyEntry.key);
        for (const currentModel of transcribeModels) {
          try {
            const response = await ai.models.generateContent({
              model: currentModel,
              contents,
            });
            return res.json({ text: response.text || "", authSource: keyEntry.source, modelUsed: currentModel });
          } catch (err: any) {
            console.warn(`[Transcribe] Model ${currentModel} (${keyEntry.source}) failed:`, err?.message || err);
            lastError = err;
          }
        }
      }
      const errMsg = extractErrorMessage(lastError, "Failed to transcribe audio");
      const isExplicitKeyAuthErr = /API key not valid|API_KEY_INVALID|permission denied|unauthenticated|401|403/i.test(errMsg);
      if (isExplicitKeyAuthErr) {
        return res.status(401).json({ error: errMsg });
      }
    }

    // Optional Groq Whisper env fallback if no Gemini key worked
    const groqKey = getServerEnvKeyForProvider("groq");
    if (groqKey) {
      try {
        const audioBuf = Buffer.from(base64Audio, "base64");
        const ext = /wav/i.test(String(mimeType)) ? "wav" : /mp3|mpeg/i.test(String(mimeType)) ? "mp3" : "webm";
        const form = new FormData();
        form.append("file", new Blob([audioBuf], { type: mimeType || "audio/webm" }), `audio.${ext}`);
        form.append("model", "whisper-large-v3-turbo");
        form.append("language", "ar");
        const gRes = await fetch("https://api.groq.com/openai/v1/audio/transcriptions", {
          method: "POST",
          headers: { Authorization: `Bearer ${groqKey}` },
          body: form,
          signal: AbortSignal.timeout(25000),
        });
        if (gRes.ok) {
          const gJson: any = await gRes.json();
          if (typeof gJson?.text === "string") {
            return res.json({ text: gJson.text, authSource: "env_groq", modelUsed: "whisper-large-v3-turbo" });
          }
        }
      } catch (e: any) {
        console.warn("[Transcribe-GroqFallback] Warning:", e?.message || e);
      }
    }

    // Keyless Bearer public audio transcription attempt via Pollinations openai-audio
    try {
      const audioFmt = /mp3|mpeg/i.test(String(mimeType)) ? "mp3" : "wav";
      const runPublicAudioAttempt = () =>
        fetch("https://text.pollinations.ai/openai", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            Authorization: "Bearer public",
          },
          body: JSON.stringify({
            model: "openai-audio",
            messages: [
              {
                role: "user",
                content: [
                  { type: "text", text: "Transcribe this audio accurately into Arabic text. Return only the transcribed text." },
                  { type: "input_audio", input_audio: { data: base64Audio, format: audioFmt } },
                ],
              },
            ],
          }),
          signal: AbortSignal.timeout(60000),
        });

      let pAudio = await runPublicAudioAttempt();
      if (pAudio.status === 402 || pAudio.status === 429) {
        await new Promise((resolve) => setTimeout(resolve, 2500));
        pAudio = await runPublicAudioAttempt();
      }
      if (pAudio.ok) {
        const pData: any = await pAudio.json();
        const transcribed = pData?.choices?.[0]?.message?.content;
        if (typeof transcribed === "string") {
          return res.json({ text: transcribed.trim(), authSource: "public", modelUsed: "openai-audio (public)" });
        }
      }
    } catch (e: any) {
      console.warn("[Transcribe-PublicAudio] Warning:", e?.message || e);
    }

    return res.status(lastError ? 500 : 503).json({
      error: lastError
        ? extractErrorMessage(lastError, "تعذر تفريغ الصوت")
        : "بوابة تفريغ الصوت العامة مشغولة مؤقتاً؛ يمكنك الإملاء مباشرة أو إضافة مفتاح Gemini في الإعدادات.",
    });
  });

  const isSafeExternalUrl = (rawUrl: string): URL | null => {
    try {
      const parsed = new URL(rawUrl);
      if (parsed.protocol !== "http:" && parsed.protocol !== "https:") return null;
      const host = parsed.hostname.toLowerCase();
      if (
        !host ||
        host === "localhost" ||
        host === "0.0.0.0" ||
        host === "::1" ||
        host === "[::1]" ||
        host.endsWith(".local") ||
        host.endsWith(".internal") ||
        host.startsWith("127.") ||
        host.startsWith("10.") ||
        host.startsWith("192.168.") ||
        host.startsWith("169.254.") ||
        /^172\.(1[6-9]|2\d|3[0-1])\./.test(host) ||
        /^fc00:|^fd[0-9a-f]{2}:|^fe80:/i.test(host.replace(/^\[|\]$/g, ""))
      ) {
        return null;
      }
      return parsed;
    } catch {
      return null;
    }
  };

  // Proxy endpoint for fetching images to avoid CORS
  app.get("/api/proxy/image", async (req, res) => {
    const imageUrl = typeof req.query.url === "string" ? req.query.url.trim() : "";
    const parsedUrl = imageUrl ? isSafeExternalUrl(imageUrl) : null;
    if (!parsedUrl) {
      return res.status(400).send("Valid external http/https URL is required");
    }
    try {
      const response = await fetch(parsedUrl.toString(), {
        signal: AbortSignal.timeout(15000),
      });
      if (!response.ok) {
        return res.status(response.status).send(`Failed to fetch image: ${response.statusText}`);
      }
      const arrayBuffer = await response.arrayBuffer();
      const buffer = Buffer.from(arrayBuffer);
      const contentType = response.headers.get("content-type") || "image/jpeg";

      res.setHeader("Content-Type", contentType);
      res.setHeader("Cache-Control", "public, max-age=86400");
      res.send(buffer);
    } catch (error: any) {
      res.status(502).send(error.message || "Failed to fetch image");
    }
  });

  // Proxy endpoint for fetching audio to avoid CORS and network blocks
  app.get("/api/proxy/audio", async (req, res) => {
    const audioUrl = typeof req.query.url === "string" ? req.query.url.trim() : "";
    const parsedUrl = audioUrl ? isSafeExternalUrl(audioUrl) : null;
    if (!parsedUrl) {
      return res.status(400).send("Valid external http/https URL is required");
    }
    try {
      const response = await fetch(parsedUrl.toString(), {
        signal: AbortSignal.timeout(15000),
      });
      if (!response.ok) {
        return res.status(response.status).send(`Failed to fetch audio: ${response.statusText}`);
      }
      const arrayBuffer = await response.arrayBuffer();
      const buffer = Buffer.from(arrayBuffer);
      const contentType = response.headers.get("content-type") || "audio/mpeg";

      res.setHeader("Content-Type", contentType);
      res.setHeader("Cache-Control", "public, max-age=31536000");
      res.send(buffer);
    } catch (error: any) {
      res.status(502).send(error.message || "Failed to fetch audio");
    }
  });

  const ALL_MODEL_PROVIDER_KEYS = [
    "gemini",
    "groq",
    "deepseek",
    "openrouter",
    "kilogateway",
    "routeway",
    "pollinations",
    "pollinations_text",
    "mistral",
    "huggingface",
    "opencode",
    "alphagenome",
    "deepmind_med",
  ] as const;

  let cachedOpenRouterRawModels: string[] | null = null;
  let cachedOpenRouterRawExpires = 0;

  async function getSharedOpenRouterModelIds(optionalKey?: string, forceRefresh = false): Promise<string[]> {
    if (!forceRefresh && cachedOpenRouterRawModels && Date.now() < cachedOpenRouterRawExpires) {
      return cachedOpenRouterRawModels;
    }
    try {
      const headers: Record<string, string> = {};
      if (optionalKey) headers.Authorization = `Bearer ${optionalKey}`;
      const response = await fetch("https://openrouter.ai/api/v1/models", {
        headers,
        signal: AbortSignal.timeout(10000),
      });
      if (response.ok) {
        const data: any = await response.json();
        if (Array.isArray(data?.data)) {
          const ids = data.data.map((m: any) => String(m?.id || "").trim()).filter(Boolean);
          if (ids.length > 0) {
            cachedOpenRouterRawModels = Array.from(new Set(ids));
            cachedOpenRouterRawExpires = Date.now() + 5 * 60 * 1000;
            return cachedOpenRouterRawModels;
          }
        }
      }
    } catch (e) {
      console.warn("[Models] Shared OpenRouter fetch failed:", (e as any)?.message || e);
    }
    return cachedOpenRouterRawModels || [];
  }

  let cachedModelsDevCatalog: Record<string, any> | null = null;
  let cachedModelsDevExpires = 0;
  let inFlightModelsDevPromise: Promise<Record<string, any>> | null = null;

  async function getSharedModelsDevCatalog(forceRefresh = false): Promise<Record<string, any>> {
    if (!forceRefresh && cachedModelsDevCatalog && Date.now() < cachedModelsDevExpires) {
      return cachedModelsDevCatalog;
    }
    if (!forceRefresh && inFlightModelsDevPromise) {
      return inFlightModelsDevPromise;
    }
    inFlightModelsDevPromise = (async () => {
      try {
        const res = await fetch("https://models.dev/api.json", {
          signal: AbortSignal.timeout(10000),
        });
        if (res.ok) {
          const json: any = await res.json();
          if (json && typeof json === "object") {
            cachedModelsDevCatalog = json;
            cachedModelsDevExpires = Date.now() + 5 * 60 * 1000;
            return cachedModelsDevCatalog;
          }
        }
      } catch (e) {
        console.warn("[Models] Shared models.dev fetch failed:", (e as any)?.message || e);
      } finally {
        inFlightModelsDevPromise = null;
      }
      return cachedModelsDevCatalog || {};
    })();
    return inFlightModelsDevPromise;
  }

  async function fetchProviderModelsCatalog(
    provider: string,
    apiKey?: string,
    authHeader?: string,
    forceRefresh = false
  ): Promise<string[]> {
    const { key: finalKey } = resolveProviderApiKey(provider, apiKey, authHeader);

    if (provider === "pollinations_text") {
      const classicSet = new Set<string>();
      const liveSet = new Set<string>();
      const [genTextRes, legacyOpenAiRes] = await Promise.allSettled([
        fetch("https://gen.pollinations.ai/text/models", { signal: AbortSignal.timeout(9000) }),
        fetch("https://text.pollinations.ai/openai/models", { signal: AbortSignal.timeout(8000) }),
      ]);

      if (legacyOpenAiRes.status === "fulfilled" && legacyOpenAiRes.value.ok) {
        try {
          const data: any = await legacyOpenAiRes.value.json();
          const arr = Array.isArray(data) ? data : Array.isArray(data?.data) ? data.data : [];
          for (const item of arr) {
            const id = typeof item === "string" ? item.trim() : String(item?.name || item?.id || "").trim();
            if (id && !id.includes("deprecated")) classicSet.add(id);
          }
        } catch {
          // ignore
        }
      }

      if (genTextRes.status === "fulfilled" && genTextRes.value.ok) {
        try {
          const data: any = await genTextRes.value.json();
          const arr = Array.isArray(data) ? data : Array.isArray(data?.data) ? data.data : [];
          for (const item of arr) {
            const id = typeof item === "string" ? item.trim() : String(item?.name || item?.id || "").trim();
            if (id && !id.includes("deprecated")) liveSet.add(id);
          }
        } catch {
          // ignore
        }
      }

      if (liveSet.size === 0) {
        try {
          const fallbackRes = await fetch("https://gen.pollinations.ai/v1/models", { signal: AbortSignal.timeout(8000) });
          if (fallbackRes.ok) {
            const data: any = await fallbackRes.json();
            const arr = Array.isArray(data?.data) ? data.data : [];
            for (const item of arr) {
              const id = String(item?.id || item?.name || "").trim();
              if (id && !id.includes("deprecated")) liveSet.add(id);
            }
          }
        } catch {
          // ignore
        }
      }

      return Array.from(new Set([...Array.from(classicSet), ...Array.from(liveSet).sort()]));
    }

    if (provider === "pollinations") {
      const classicSet = new Set<string>();
      const liveSet = new Set<string>();
      const [genImgRes, legacyImgRes] = await Promise.allSettled([
        fetch("https://gen.pollinations.ai/image/models", { signal: AbortSignal.timeout(9000) }),
        fetch("https://image.pollinations.ai/models", { signal: AbortSignal.timeout(8000) }),
      ]);

      if (legacyImgRes.status === "fulfilled" && legacyImgRes.value.ok) {
        try {
          const data: any = await legacyImgRes.value.json();
          const arr = Array.isArray(data) ? data : Array.isArray(data?.data) ? data.data : [];
          for (const item of arr) {
            const id = typeof item === "string" ? item.trim() : String(item?.name || item?.id || "").trim();
            if (id) classicSet.add(id);
          }
        } catch {
          // ignore
        }
      }

      if (genImgRes.status === "fulfilled" && genImgRes.value.ok) {
        try {
          const data: any = await genImgRes.value.json();
          const arr = Array.isArray(data) ? data : Array.isArray(data?.data) ? data.data : [];
          for (const item of arr) {
            const id = typeof item === "string" ? item.trim() : String(item?.name || item?.id || "").trim();
            if (id) liveSet.add(id);
          }
        } catch {
          // ignore
        }
      }
      return Array.from(new Set([...Array.from(classicSet), ...Array.from(liveSet).sort()]));
    }

    if (provider === "alphagenome") {
      const agSet = new Set<string>();
      try {
        const [modelsDocRes, readmeRes] = await Promise.allSettled([
          fetch("https://raw.githubusercontent.com/google-deepmind/alphagenome/main/docs/source/api/models.md", { signal: AbortSignal.timeout(8000) }),
          fetch("https://raw.githubusercontent.com/google-deepmind/alphagenome/main/README.md", { signal: AbortSignal.timeout(8000) }),
        ]);
        if (modelsDocRes.status === "fulfilled" && modelsDocRes.value.ok) {
          const md = await modelsDocRes.value.text();
          if (/models_v2|AlphaGenome 2/i.test(md)) agSet.add("alphagenome-2");
          if (/models_v1|AlphaGenome 1/i.test(md)) agSet.add("alphagenome-1");
        }
        if (readmeRes.status === "fulfilled" && readmeRes.value.ok) {
          const rm = await readmeRes.value.text();
          if (/models\.v2|alphagenome2/i.test(rm)) agSet.add("alphagenome-2");
          if (/alphagenome_atlas/i.test(rm)) agSet.add("alphagenome-atlas");
          if (/AlphaGenome/i.test(rm) && !agSet.has("alphagenome-1")) agSet.add("alphagenome-1");
        }
      } catch {
        // ignore network hiccup
      }
      if (agSet.size === 0) agSet.add("alphagenome-2");
      return Array.from(agSet);
    }

    if (provider === "deepmind_med") {
      const liveMed = new Set<string>();
      const [
        afCheckRes,
        amCheckRes,
        medRes,
        txRes,
        foundRes,
        modelsDevCatalog,
        vertexDocsRes,
        agList,
      ] = await Promise.allSettled([
        fetch("https://alphafold.ebi.ac.uk/api/prediction/P00520", { method: "HEAD", signal: AbortSignal.timeout(6000) }),
        fetch("https://rest.ensembl.org/info/software?content-type=application/json", { signal: AbortSignal.timeout(6000) }),
        fetch("https://huggingface.co/api/models?author=google&search=med&limit=100", { signal: AbortSignal.timeout(8000) }),
        fetch("https://huggingface.co/api/models?author=google&search=txgemma&limit=100", { signal: AbortSignal.timeout(8000) }),
        fetch("https://huggingface.co/api/models?author=google&search=foundation&limit=60", { signal: AbortSignal.timeout(8000) }),
        getSharedModelsDevCatalog(forceRefresh),
        fetch("https://cloud.google.com/vertex-ai/generative-ai/docs/models.md.txt", { signal: AbortSignal.timeout(8000) }),
        fetchProviderModelsCatalog("alphagenome", apiKey, authHeader, forceRefresh),
      ]);

      if (afCheckRes.status === "fulfilled" && afCheckRes.value.ok) liveMed.add("alphafold-db");
      if (amCheckRes.status === "fulfilled" && amCheckRes.value.ok) liveMed.add("alphamissense-vep");

      for (const r of [medRes, txRes, foundRes]) {
        if (r.status !== "fulfilled" || !r.value.ok) continue;
        try {
          const arr: any = await r.value.json();
          if (Array.isArray(arr)) {
            for (const item of arr) {
              const id = String(item?.id || "").trim();
              if (id && /^google\/(med|txgemma|derm|cxr|path|hear|siglip|bio)/i.test(id)) {
                liveMed.add(id);
              }
            }
          }
        } catch {
          // ignore
        }
      }

      if (vertexDocsRes.status === "fulfilled" && vertexDocsRes.value.ok) {
        try {
          const md = await vertexDocsRes.value.text();
          if (/\bMedLM-medium\b/i.test(md)) liveMed.add("medlm-medium");
          if (/\bMedLM-large\b/i.test(md)) liveMed.add("medlm-large");
          if (/\bMed-PaLM\b/i.test(md)) liveMed.add("med-palm-2");
        } catch {
          // ignore
        }
      }

      if (modelsDevCatalog.status === "fulfilled") {
        const vertexModels = Object.keys(modelsDevCatalog.value?.["google-vertex"]?.models || {});
        for (const id of vertexModels) {
          if (/^(medlm|med-palm|medgemma|txgemma)/i.test(id)) {
            liveMed.add(id);
          }
        }
      }

      if (agList.status === "fulfilled" && Array.isArray(agList.value)) {
        for (const id of agList.value) liveMed.add(id);
      }

      return Array.from(liveMed).sort();
    }

    if (provider === "opencode") {
      try {
        return await getOpenCodeChatModels(true);
      } catch (e: any) {
        console.warn("OpenCode models fetch fallback:", e?.message || e);
        return [...OPENCODE_CURATED_MODELS];
      }
    }

    if (provider === "gemini") {
      const candidateKeys = getCandidateGeminiKeys(apiKey, authHeader);
      const officialSet = new Set<string>();

      const keyListPromise = (async () => {
        for (const keyEntry of candidateKeys) {
          try {
            const collectedForKey: string[] = [];
            let pageToken = "";
            for (let page = 0; page < 10; page++) {
              const url =
                `https://generativelanguage.googleapis.com/v1beta/models?pageSize=1000&key=${encodeURIComponent(keyEntry.key)}` +
                (pageToken ? `&pageToken=${encodeURIComponent(pageToken)}` : "");
              const response = await fetch(url, { signal: AbortSignal.timeout(9000) });
              if (!response.ok) {
                throw new Error(`Gemini API returned status ${response.status}`);
              }
              const data: any = await response.json();
              if (Array.isArray(data?.models)) {
                for (const m of data.models) {
                  const cleanName = String(m?.name || "").replace(/^models\//, "").trim();
                  if (cleanName) collectedForKey.push(cleanName);
                }
              }
              pageToken = typeof data?.nextPageToken === "string" ? data.nextPageToken.trim() : "";
              if (!pageToken) break;
            }
            if (collectedForKey.length > 0) {
              collectedForKey.forEach((m) => officialSet.add(m));
              break;
            }
          } catch (fetchError: any) {
            console.warn(`Gemini models list (${keyEntry.source}) failed:`, fetchError?.message || fetchError);
          }
        }
      })();

      const [
        _keyDone,
        googleDocsRes,
        vertexDocsRes,
        modelsDevRes,
        openRouterRes,
        openCodeInferenceRes,
      ] = await Promise.allSettled([
        keyListPromise,
        fetch("https://ai.google.dev/gemini-api/docs/models.md.txt", { signal: AbortSignal.timeout(9000) }),
        fetch("https://cloud.google.com/vertex-ai/generative-ai/docs/models.md.txt", { signal: AbortSignal.timeout(8000) }),
        getSharedModelsDevCatalog(forceRefresh),
        getSharedOpenRouterModelIds(undefined, forceRefresh),
        fetch("https://opencode.ai/inference/v1/models", { signal: AbortSignal.timeout(6000) }),
      ]);

      // Parse official Google Gemini API markdown docs (backticked model IDs & models/... paths)
      if (googleDocsRes.status === "fulfilled" && googleDocsRes.value.ok) {
        try {
          const mdText = await googleDocsRes.value.text();
          const backtickRe = /`([a-z0-9][a-z0-9._-]{3,})`/gi;
          let m: RegExpExecArray | null;
          while ((m = backtickRe.exec(mdText)) !== null) {
            const id = m[1].replace(/^models\//, "").trim().toLowerCase();
            if (
              /^(gemini|imagen|veo|lyria|gemma|deep-research|antigravity|genie)-/i.test(id) &&
              !/\.(dev|md|txt|json)$|-models$/i.test(id)
            ) {
              officialSet.add(id);
            }
          }
          const pathRe = /models\/([a-z0-9][a-z0-9._-]{3,})/gi;
          while ((m = pathRe.exec(mdText)) !== null) {
            const id = m[1].trim().toLowerCase();
            if (/^(gemini|imagen|veo|lyria|gemma|deep-research|antigravity|genie)-/i.test(id) && !id.endsWith("-models")) {
              officialSet.add(id);
            }
          }
        } catch {
          // ignore parse error
        }
      }

      if (vertexDocsRes.status === "fulfilled" && vertexDocsRes.value.ok) {
        try {
          const vMd = await vertexDocsRes.value.text();
          const vMatches = vMd.match(/`(gemini|imagen|veo|lyria|gemma)-[a-z0-9._-]+`/gi) || [];
          for (const raw of vMatches) {
            const id = raw.slice(1, -1).trim().toLowerCase();
            if (id && !id.endsWith("-models")) officialSet.add(id);
          }
        } catch {
          // ignore
        }
      }

      if (modelsDevRes.status === "fulfilled") {
        const googleModels = Object.keys(modelsDevRes.value?.google?.models || {});
        const vertexModels = Object.keys(modelsDevRes.value?.["google-vertex"]?.models || {});
        for (const id of [...googleModels, ...vertexModels]) {
          if (!id || id.includes(":batch")) continue;
          if (/^(gemini|imagen|veo|lyria|gemma|deep-research|genie)-/i.test(id)) {
            officialSet.add(id);
          }
        }
      }

      if (openRouterRes.status === "fulfilled") {
        for (const id of openRouterRes.value) {
          if (id.startsWith("google/")) {
            const clean = id.replace(/^google\//, "").replace(/:free$/, "").trim();
            if (clean && /^(gemini|imagen|veo|lyria|gemma)-/i.test(clean)) {
              officialSet.add(clean);
            }
          }
        }
      }

      if (openCodeInferenceRes.status === "fulfilled" && openCodeInferenceRes.value.ok) {
        try {
          const ocJson: any = await openCodeInferenceRes.value.json();
          if (Array.isArray(ocJson?.data)) {
            for (const item of ocJson.data) {
              const id = String(item?.id || "").trim();
              if (/^(gemini-|imagen-|veo-|lyria-|gemma-)/i.test(id)) {
                officialSet.add(id);
              }
            }
          }
        } catch {
          // ignore
        }
      }

      if (officialSet.size === 0) {
        throw new Error("تعذر جلب قائمة نماذج Google Gemini الرسمية حالياً");
      }

      return Array.from(officialSet).sort((a, b) => b.localeCompare(a, undefined, { numeric: true }));
    }

    if (provider === "openrouter") {
      const models = await getSharedOpenRouterModelIds(finalKey, forceRefresh);
      if (models.length > 0) {
        return Array.from(new Set(models)).sort();
      }
      throw new Error("OpenRouter API returned no models");
    }

    if (provider === "kilogateway") {
      const kiloSet = new Set<string>();
      const kiloHeaders: Record<string, string> = {
        Authorization: `Bearer ${finalKey || "anonymous"}`,
      };
      const [gwRes, orRes] = await Promise.allSettled([
        fetch("https://api.kilo.ai/api/gateway/models", { headers: kiloHeaders, signal: AbortSignal.timeout(10000) }),
        fetch("https://api.kilo.ai/api/openrouter/models", { headers: kiloHeaders, signal: AbortSignal.timeout(10000) }),
      ]);
      for (const resItem of [gwRes, orRes]) {
        if (resItem.status !== "fulfilled" || !resItem.value.ok) continue;
        try {
          const data: any = await resItem.value.json();
          const arr = Array.isArray(data?.data) ? data.data : Array.isArray(data) ? data : [];
          for (const m of arr) {
            const id = String(m?.id || "").trim();
            if (id) kiloSet.add(id);
          }
        } catch {
          // ignore
        }
      }
      if (kiloSet.size > 0) {
        const isFreeKilo = (id: string) =>
          id === "kilo-auto/free" || id === "openrouter/free" || id.endsWith(":free") || id.endsWith("-free");
        return Array.from(kiloSet).sort((a, b) => {
          const af = isFreeKilo(a) ? 0 : 1;
          const bf = isFreeKilo(b) ? 0 : 1;
          if (af !== bf) return af - bf;
          return a.localeCompare(b);
        });
      }
      throw new Error("Kilo Gateway API returned no models");
    }

    if (provider === "routeway") {
      const response = await fetch("https://api.routeway.ai/v1/models", {
        headers: finalKey ? { Authorization: `Bearer ${finalKey}` } : {},
        signal: AbortSignal.timeout(9000),
      });
      if (!response.ok) {
        const errText = await response.text().catch(() => "");
        throw new Error(`Routeway API returned status ${response.status}: ${errText.substring(0, 100)}`);
      }
      const data: any = await response.json();
      const models: string[] = Array.isArray(data?.data) ? data.data.map((m: any) => String(m?.id || "").trim()).filter(Boolean) : [];
      return Array.from(new Set(models)).sort();
    }

    if (provider === "huggingface") {
      const hfSet = new Set<string>();
      const routerHeaders: Record<string, string> = finalKey ? { Authorization: `Bearer ${finalKey}` } : {};
      const [
        routerRes,
        hubPopularRes,
        hubMedRes,
        hubTxRes,
        modelsDevRes,
      ] = await Promise.allSettled([
        fetch("https://router.huggingface.co/v1/models", { headers: routerHeaders, signal: AbortSignal.timeout(9000) }),
        fetch("https://huggingface.co/api/models?inference=warm&sort=downloads&direction=-1&limit=200", { signal: AbortSignal.timeout(9000) }),
        fetch("https://huggingface.co/api/models?search=medgemma&limit=50", { signal: AbortSignal.timeout(8000) }),
        fetch("https://huggingface.co/api/models?search=txgemma&limit=50", { signal: AbortSignal.timeout(8000) }),
        getSharedModelsDevCatalog(forceRefresh),
      ]);

      if (routerRes.status === "fulfilled" && routerRes.value.ok) {
        try {
          const routerData: any = await routerRes.value.json();
          if (Array.isArray(routerData?.data)) {
            for (const item of routerData.data) {
              const id = String(item?.id || "").trim();
              if (id) hfSet.add(id);
            }
          }
        } catch {
          // ignore
        }
      }

      for (const r of [hubPopularRes, hubMedRes, hubTxRes]) {
        if (r.status !== "fulfilled" || !r.value.ok) continue;
        try {
          const arr: any = await r.value.json();
          if (Array.isArray(arr)) {
            for (const item of arr) {
              const id = String(item?.id || "").trim();
              if (id) hfSet.add(id);
            }
          }
        } catch {
          // ignore
        }
      }

      if (modelsDevRes.status === "fulfilled") {
        for (const id of Object.keys(modelsDevRes.value?.huggingface?.models || {})) {
          if (id) hfSet.add(id);
        }
      }

      return Array.from(hfSet).sort();
    }

    if (provider === "groq") {
      const groqSet = new Set<string>();
      const [liveGroqRes, modelsDevRes, groqDocsRes] = await Promise.allSettled([
        finalKey
          ? fetch("https://api.groq.com/openai/v1/models", {
              headers: { Authorization: `Bearer ${finalKey}` },
              signal: AbortSignal.timeout(9000),
            })
          : Promise.resolve(null),
        getSharedModelsDevCatalog(forceRefresh),
        fetch("https://console.groq.com/docs/models", { signal: AbortSignal.timeout(9000) }),
      ]);

      if (liveGroqRes.status === "fulfilled" && liveGroqRes.value && liveGroqRes.value.ok) {
        try {
          const data: any = await liveGroqRes.value.json();
          const live: string[] = Array.isArray(data?.data) ? data.data.map((m: any) => String(m?.id || "").trim()).filter(Boolean) : [];
          live.forEach((m) => groqSet.add(m));
        } catch {
          // ignore
        }
      }

      if (modelsDevRes.status === "fulfilled") {
        for (const id of Object.keys(modelsDevRes.value?.groq?.models || {})) {
          if (id) groqSet.add(id);
        }
      }

      if (groqDocsRes.status === "fulfilled" && groqDocsRes.value.ok) {
        try {
          const html = await groqDocsRes.value.text();
          const extracted =
            html.match(
              /\b(?:llama-[0-9][a-z0-9._-]+|whisper-large-[a-z0-9._-]+|gemma2-[a-z0-9._-]+|mixtral-[a-z0-9._-]+|allam-[a-z0-9._-]+|meta-llama\/[a-z0-9._-]+|openai\/gpt-oss-[a-z0-9._-]+|qwen\/qwen[a-z0-9._-]+|moonshotai\/kimi-[a-z0-9._-]+|canopylabs\/[a-z0-9._-]+|playai-tts(?:-arabic)?)\b/g
            ) || [];
          for (const rawId of extracted) {
            const id = rawId.trim();
            if (!id || /-(price|limits)$|\.(svg|png|js|css)$/i.test(id)) continue;
            groqSet.add(id);
          }
        } catch {
          // ignore
        }
      }

      return Array.from(groqSet).sort();
    }

    if (provider === "mistral") {
      const mistralSet = new Set<string>();
      const [liveRes, modelsDevRes, orRes] = await Promise.allSettled([
        finalKey
          ? fetch("https://api.mistral.ai/v1/models", {
              headers: { Authorization: `Bearer ${finalKey}` },
              signal: AbortSignal.timeout(9000),
            })
          : Promise.resolve(null),
        getSharedModelsDevCatalog(forceRefresh),
        getSharedOpenRouterModelIds(undefined, forceRefresh),
      ]);

      if (liveRes.status === "fulfilled" && liveRes.value && liveRes.value.ok) {
        try {
          const data: any = await liveRes.value.json();
          const live: string[] = Array.isArray(data?.data) ? data.data.map((m: any) => String(m?.id || "").trim()).filter(Boolean) : [];
          live.forEach((m) => mistralSet.add(m));
        } catch {
          // ignore
        }
      }

      if (modelsDevRes.status === "fulfilled") {
        for (const id of Object.keys(modelsDevRes.value?.mistral?.models || {})) {
          if (id) mistralSet.add(id);
        }
      }

      if (orRes.status === "fulfilled") {
        for (const id of orRes.value) {
          if (id.startsWith("mistralai/")) {
            const clean = id.replace(/^mistralai\//, "").replace(/:free$/, "").trim();
            if (clean) mistralSet.add(clean);
          }
        }
      }

      return Array.from(mistralSet).sort();
    }

    if (provider === "deepseek") {
      const dsSet = new Set<string>();
      const [liveRes, modelsDevRes, orRes, docsRes] = await Promise.allSettled([
        finalKey
          ? fetch("https://api.deepseek.com/models", {
              headers: { Authorization: `Bearer ${finalKey}` },
              signal: AbortSignal.timeout(9000),
            })
          : Promise.resolve(null),
        getSharedModelsDevCatalog(forceRefresh),
        getSharedOpenRouterModelIds(undefined, forceRefresh),
        fetch("https://api-docs.deepseek.com/quick_start/pricing", { signal: AbortSignal.timeout(8000) }),
      ]);

      if (liveRes.status === "fulfilled" && liveRes.value && liveRes.value.ok) {
        try {
          const data: any = await liveRes.value.json();
          const apiModels = Array.isArray(data?.data) ? data.data.map((m: any) => String(m?.id || "").trim()).filter(Boolean) : [];
          apiModels.forEach((m) => dsSet.add(m));
        } catch {
          // ignore
        }
      }

      if (modelsDevRes.status === "fulfilled") {
        for (const id of Object.keys(modelsDevRes.value?.deepseek?.models || {})) {
          if (id) dsSet.add(id);
        }
      }

      if (orRes.status === "fulfilled") {
        for (const id of orRes.value) {
          if (id.startsWith("deepseek/")) {
            const clean = id.replace(/^deepseek\//, "").replace(/:free$/, "").trim();
            if (clean) dsSet.add(clean);
          }
        }
      }

      if (docsRes.status === "fulfilled" && docsRes.value.ok) {
        try {
          const html = await docsRes.value.text();
          const tokens = html.match(/\bdeepseek-(?:chat|reasoner|coder|flash|v[0-9][a-z0-9._-]*|r[0-9][a-z0-9._-]*)\b/gi) || [];
          for (const t of tokens) {
            const clean = t.trim().toLowerCase();
            if (clean && !/\.(jpeg|jpg|png|svg|css|js)$/.test(clean)) {
              dsSet.add(clean);
            }
          }
        } catch {
          // ignore
        }
      }

      return Array.from(dsSet).sort();
    }

    throw new Error("المزود غير مدعوم للتحديث التلقائي");
  }

  // Batch fetch ALL providers' model IDs dynamically in one call (supports set all model id)
  const handleFetchAllModels = async (req: express.Request, res: express.Response) => {
    try {
      const bodyKeys = (req.body && typeof req.body.apiKeys === "object" && req.body.apiKeys) ? req.body.apiKeys : {};
      const forceRefresh = Boolean(req.body?.force || req.query?.force === "1" || req.query?.force === "true");
      const modelsByProvider: Record<string, string[]> = {};
      const errors: Record<string, string> = {};

      await Promise.allSettled(
        ALL_MODEL_PROVIDER_KEYS.map(async (prov) => {
          try {
            const key = typeof bodyKeys[prov] === "string" ? bodyKeys[prov] : undefined;
            const list = await fetchProviderModelsCatalog(prov, key, req.headers.authorization, forceRefresh);
            modelsByProvider[prov] = Array.from(new Set(list.filter(Boolean)));
          } catch (err: any) {
            errors[prov] = err?.message || "Failed to fetch";
          }
        })
      );

      const totalModels = Object.values(modelsByProvider).reduce((sum, list) => sum + list.length, 0);
      res.status(200).json({
        ok: true,
        modelsByProvider,
        totalModels,
        syncedAt: Date.now(),
        errors: Object.keys(errors).length > 0 ? errors : undefined,
      });
    } catch (error: any) {
      res.status(500).json({ error: error?.message || "فشل جلب كافة النماذج من المزودين" });
    }
  };

  app.get("/api/models/all", handleFetchAllModels);
  app.post("/api/models/all", handleFetchAllModels);

  // Fetch models dynamically from single provider source
  app.get("/api/models/:provider", async (req, res) => {
    try {
      const forceRefresh = req.query?.force === "1" || req.query?.force === "true";
      const models = await fetchProviderModelsCatalog(req.params.provider, undefined, req.headers.authorization, forceRefresh);
      res.status(200).json({ models });
    } catch (error: any) {
      res.status(500).json({ error: error?.message || "فشل جلب النماذج من المصدر" });
    }
  });

  app.post("/api/models/:provider", async (req, res) => {
    const { provider } = req.params;
    const { apiKey, force } = req.body || {};
    const forceRefresh = Boolean(force || req.query?.force === "1" || req.query?.force === "true");
    try {
      const models = await fetchProviderModelsCatalog(provider, apiKey, req.headers.authorization, forceRefresh);
      if (models.length === 0) {
        throw new Error("لم يتم العثور على أي نماذج نشطة للمزود");
      }
      res.status(200).json({ models });
    } catch (error: any) {
      console.error(`Error fetching models for ${provider}:`, error);
      res.status(500).json({ error: error?.message || "فشل جلب النماذج من المصدر" });
    }
  });

  // Google DeepMind AlphaGenome Official gRPC Client (dns:///gdmscience.googleapis.com:443)
  let cachedAlphaGenomeClients: { v2Client: any; v1Client: any } | null = null;
  function getAlphaGenomeGrpcClients() {
    if (cachedAlphaGenomeClients) return cachedAlphaGenomeClients;
    const serverDir = typeof __dirname !== "undefined" ? __dirname : process.cwd();
    const protoCandidates = [
      path.resolve(process.cwd(), "protos"),
      path.resolve(serverDir, "..", "protos"),
      path.resolve(serverDir, "protos"),
    ];
    const protoIncludeDir = protoCandidates.find((p) => fs.existsSync(p)) || protoCandidates[0];
    const packageDefinition = protoLoader.loadSync(
      [
        "alphagenome/protos/v2/dna_model_service.proto",
        "alphagenome/protos/v1/dna_model_service.proto",
      ],
      {
        keepCase: true,
        longs: Number,
        enums: String,
        defaults: true,
        oneofs: true,
        includeDirs: [protoIncludeDir],
      }
    );
    const loaded: any = grpc.loadPackageDefinition(packageDefinition);
    const V2Service = loaded.google.gdm.gdmscience.alphagenome.v2main.DnaModelServiceV2;
    const V1Service = loaded.google.gdm.gdmscience.alphagenome.v1main.DnaModelService;
    const channelOpts = {
      "grpc.max_send_message_length": -1,
      "grpc.max_receive_message_length": -1,
    };
    const v2Client = new V2Service("gdmscience.googleapis.com:443", grpc.credentials.createSsl(), channelOpts);
    const v1Client = new V1Service("gdmscience.googleapis.com:443", grpc.credentials.createSsl(), channelOpts);
    cachedAlphaGenomeClients = { v2Client, v1Client };
    return cachedAlphaGenomeClients;
  }

  function parseAlphaGenomeOutputType(raw: string): string {
    const clean = String(raw || "").trim().toUpperCase().replace(/^OUTPUT_TYPE_/, "");
    if (!clean || clean === "EXPRESSION" || clean === "RNASEQ") return "OUTPUT_TYPE_RNA_SEQ";
    if (clean === "ATAC_SEQ" || clean === "ATAC") return "OUTPUT_TYPE_ATAC";
    if (clean === "DNASE_SEQ" || clean === "DNASE") return "OUTPUT_TYPE_DNASE";
    return `OUTPUT_TYPE_${clean}`;
  }

  function normalizeAlphaGenomeInterval(intervalStr: string, fallbackPos: number) {
    const SUPPORTED_WIDTHS = [16384, 131072, 524288, 1048576];
    const match = String(intervalStr || "").trim().match(/^(chr[0-9XYM]+):(\d+)-(\d+)$/i);
    const chromosome = match ? match[1] : "chr2";
    let start = match ? Math.max(0, Number(match[2])) : Math.max(0, fallbackPos - 524288);
    let end = match ? Math.max(start + 1, Number(match[3])) : start + 1048576;
    const width = end - start;
    if (!SUPPORTED_WIDTHS.includes(width)) {
      const targetWidth = SUPPORTED_WIDTHS.reduce((best, curr) =>
        Math.abs(curr - width) < Math.abs(best - width) ? curr : best
      , 1048576);
      const mid = Math.floor((start + end) / 2);
      start = Math.max(0, mid - Math.floor(targetWidth / 2));
      end = start + targetWidth;
    }
    return { chromosome, start, end, strand: "STRAND_POSITIVE" };
  }

  function parseAlphaGenomeVariant(variantStr: string) {
    const match = String(variantStr || "").trim().match(/^(chr[0-9XYM]+):(\d+):([ACGTN]+)>([ACGTN]+)$/i);
    if (!match) return null;
    return {
      chromosome: match[1],
      position: Number(match[2]),
      reference_bases: match[3].toUpperCase(),
      alternate_bases: match[4].toUpperCase(),
    };
  }

  function parseAlphaGenomeConditions(tissues: string[]) {
    const conditionV2: Record<string, number> = {};
    const ontologyTermsV1: Array<{ ontology_type: string; id: number }> = [];
    for (const rawTerm of tissues) {
      const parts = String(rawTerm || "").split("_");
      for (const part of parts) {
        const m = part.trim().match(/^(UBERON|CLO|CL|EFO|NTR):0*(\d+)$/i);
        if (!m) continue;
        const prefix = m[1].toUpperCase();
        const idNum = Number(m[2]);
        conditionV2[prefix.toLowerCase()] = idNum;
        ontologyTermsV1.push({ ontology_type: `ONTOLOGY_TYPE_${prefix}`, id: idNum });
      }
    }
    if (Object.keys(conditionV2).length === 0) {
      conditionV2.uberon = 1157;
      ontologyTermsV1.push({ ontology_type: "ONTOLOGY_TYPE_UBERON", id: 1157 });
    }
    return { conditionV2, ontologyTermsV1 };
  }

  function summarizeTensor(tensor: any) {
    if (!tensor) return undefined;
    const shape: number[] = Array.isArray(tensor.shape) ? tensor.shape : [];
    const dataType = tensor.data_type || "DATA_TYPE_UNSPECIFIED";
    const chunk = tensor.array;
    const buf: Buffer | undefined = chunk?.data && Buffer.isBuffer(chunk.data) ? chunk.data : undefined;
    const compression = chunk?.compression_type || "COMPRESSION_TYPE_NONE";
    let stats: Record<string, number> | undefined;

    if (buf && buf.length >= 4 && compression === "COMPRESSION_TYPE_NONE") {
      if (dataType === "DATA_TYPE_FLOAT32") {
        const count = Math.min(Math.floor(buf.length / 4), 200000);
        let sum = 0;
        let max = -Infinity;
        let min = Infinity;
        for (let i = 0; i < count; i++) {
          const v = buf.readFloatLE(i * 4);
          if (Number.isFinite(v)) {
            sum += v;
            if (v > max) max = v;
            if (v < min) min = v;
          }
        }
        if (count > 0) {
          stats = { sampledElements: count, mean: Number((sum / count).toFixed(6)), min: Number(min.toFixed(6)), max: Number(max.toFixed(6)) };
        }
      } else if (dataType === "DATA_TYPE_BFLOAT16") {
        const count = Math.min(Math.floor(buf.length / 2), 200000);
        let sum = 0;
        let max = -Infinity;
        let min = Infinity;
        const f32Buf = Buffer.allocUnsafe(4);
        for (let i = 0; i < count; i++) {
          f32Buf.writeUInt16LE(0, 0);
          f32Buf.writeUInt16LE(buf.readUInt16LE(i * 2), 2);
          const v = f32Buf.readFloatLE(0);
          if (Number.isFinite(v)) {
            sum += v;
            if (v > max) max = v;
            if (v < min) min = v;
          }
        }
        if (count > 0) {
          stats = { sampledElements: count, mean: Number((sum / count).toFixed(6)), min: Number(min.toFixed(6)), max: Number(max.toFixed(6)) };
        }
      }
    }

    return {
      shape,
      dataType,
      compression,
      byteLength: buf ? buf.length : undefined,
      chunkCount: tensor.chunk_count || undefined,
      stats,
    };
  }

  function summarizeOutput(out: any) {
    if (!out) return null;
    const td = out.track_data;
    const jd = out.junction_data;
    const ge = out.gene_expression_data;
    const trackMeta = td?.metadata || ge?.track_metadata || jd?.metadata || [];
    return {
      outputType: out.output_type,
      resolutionBp: td?.resolution ?? undefined,
      trackCount: Array.isArray(trackMeta) ? trackMeta.length : 0,
      tracksPreview: Array.isArray(trackMeta)
        ? trackMeta.slice(0, 8).map((m: any) => ({
            name: m?.name,
            assay: m?.assay,
            biosample: m?.biosample?.name,
            strand: m?.strand,
            dataSource: m?.data_source,
          }))
        : [],
      tensorSummary: summarizeTensor(td?.values || jd?.values || ge?.values || out.data),
    };
  }

  // Google DeepMind AlphaGenome Variant Prediction Endpoint (gRPC with key, or Ensembl VEP+Regulatory public keyless fallback)
  app.post("/api/alphagenome/predict_variant", async (req, res) => {
    const {
      apiKey,
      interval,
      variant,
      tissues,
      outputs,
      model,
    } = req.body || {};

    const { key: finalKey, source: keySource } = resolveProviderApiKey("alphagenome", apiKey, req.headers.authorization);

    if (!interval || !variant) {
      return res.status(400).json({
        error: "الحقول المطلوبة: interval (مثال: chr2:218719413-219767989) و variant (مثال: chr2:219243701:C>T).",
      });
    }

    const parsedVariant = parseAlphaGenomeVariant(variant);
    if (!parsedVariant) {
      return res.status(400).json({
        error: "صيغة المتغير غير صالحة. الصيغة المطلوبة: chr2:219243701:C>T",
      });
    }

    const parsedInterval = normalizeAlphaGenomeInterval(interval, parsedVariant.position);
    const requestedTissues = Array.isArray(tissues) && tissues.length > 0 ? tissues : ["UBERON:0001157"];
    const { conditionV2, ontologyTermsV1 } = parseAlphaGenomeConditions(requestedTissues);
    const requestedOutputs = (Array.isArray(outputs) && outputs.length > 0 ? outputs : ["RNA_SEQ"]).map(parseAlphaGenomeOutputType);

    // Keyless Bearer public genomic analysis via Ensembl REST APIs when user set no key in app or env
    if (!finalKey) {
      try {
        const chrClean = parsedVariant.chromosome.replace(/^chr/i, "").toUpperCase();
        const pos = parsedVariant.position;
        const alt = parsedVariant.alternate_bases;
        const vepUrl = `https://rest.ensembl.org/vep/human/region/${encodeURIComponent(chrClean)}:${pos}-${pos}:1/${encodeURIComponent(alt)}?AlphaMissense=1`;
        const overlapUrl = `https://rest.ensembl.org/overlap/region/human/${encodeURIComponent(chrClean)}:${Math.max(1, pos - 2000)}-${pos + 2000}?feature=gene;feature=regulatory`;
        const ensemblHeaders = {
          Accept: "application/json",
          "User-Agent": "MidadAlRahman-BioLab/1.0",
        };
        const [vepRes, ovRes] = await Promise.allSettled([
          fetch(vepUrl, { headers: ensemblHeaders, signal: AbortSignal.timeout(15000) }),
          fetch(overlapUrl, { headers: ensemblHeaders, signal: AbortSignal.timeout(15000) }),
        ]);

        const vepData: any = vepRes.status === "fulfilled" && vepRes.value.ok ? await vepRes.value.json().catch(() => null) : null;
        const ovData: any = ovRes.status === "fulfilled" && ovRes.value.ok ? await ovRes.value.json().catch(() => []) : [];
        const firstHit = Array.isArray(vepData) ? vepData[0] : vepData;
        const transcripts = Array.isArray(firstHit?.transcript_consequences) ? firstHit.transcript_consequences : [];
        const ovArr = Array.isArray(ovData) ? ovData : [];
        const overlappingGenes = ovArr
          .filter((f: any) => f?.feature_type === "gene")
          .slice(0, 6)
          .map((g: any) => ({ id: g.id, symbol: g.external_name, biotype: g.biotype, start: g.start, end: g.end }));
        const regulatoryFeatures = ovArr
          .filter((f: any) => f?.feature_type === "regulatory")
          .slice(0, 6)
          .map((r: any) => ({ id: r.id, description: r.description, start: r.start, end: r.end }));

        return res.status(200).json({
          endpointUsed: "Ensembl VEP + Regulatory Public API (Bearer public)",
          authSource: "public",
          payload: {
            interval: `${parsedInterval.chromosome}:${parsedInterval.start}-${parsedInterval.end}`,
            variant,
            tissues: requestedTissues,
            outputs: requestedOutputs,
            model: model || "alphagenome-2",
          },
          prediction: {
            assembly: firstHit?.assembly_name || "GRCh38",
            chromosome: chrClean,
            position: pos,
            alleleString: firstHit?.allele_string || `${parsedVariant.reference_bases}/${alt}`,
            mostSevereConsequence: firstHit?.most_severe_consequence || "intergenic_variant",
            overlappingGenes,
            regulatoryFeatures,
            transcriptsPreview: transcripts.slice(0, 6).map((t: any) => ({
              geneSymbol: t.gene_symbol,
              transcriptId: t.transcript_id,
              impact: t.impact,
              consequences: t.consequence_terms,
              alphaMissense: t.alphamissense || undefined,
            })),
          },
        });
      } catch (publicErr: any) {
        return res.status(502).json({
          error: publicErr?.message || "تعذر الاستعلام الجيني عبر البوابة العامة مؤقتاً.",
        });
      }
    }

    try {
      const { v2Client, v1Client } = getAlphaGenomeGrpcClients();
      const metadata = new grpc.Metadata();
      metadata.set("x-goog-api-key", finalKey);

      const useV1 = String(model || "").trim() === "alphagenome-1";
      console.log(`[AlphaGenome-gRPC] Calling gdmscience.googleapis.com:443 (${useV1 ? "v1" : "v2"}) variant=${variant} interval=${parsedInterval.chromosome}:${parsedInterval.start}-${parsedInterval.end}`);

      if (!useV1) {
        const v2Req: Record<string, any> = {
          interval: parsedInterval,
          variant: parsedVariant,
          organism: "ORGANISM_HOMO_SAPIENS",
          requested_outputs: requestedOutputs,
          condition: conditionV2,
        };

        const rawResp: any = await new Promise((resolve, reject) => {
          v2Client.PredictVariant(
            v2Req,
            metadata,
            { deadline: Date.now() + 45000 },
            (err: any, response: any) => (err ? reject(err) : resolve(response))
          );
        });

        return res.status(200).json({
          endpointUsed: "gRPC dns:///gdmscience.googleapis.com:443 (DnaModelServiceV2.PredictVariant)",
          payload: {
            interval: `${parsedInterval.chromosome}:${parsedInterval.start}-${parsedInterval.end}`,
            variant,
            tissues: requestedTissues,
            outputs: requestedOutputs,
            model: model || "alphagenome-2",
          },
          prediction: {
            referenceOutputs: (rawResp?.reference_outputs || []).map(summarizeOutput),
            alternateOutputs: (rawResp?.alternate_outputs || []).map(summarizeOutput),
          },
        });
      }

      // V1 Bidirectional Streaming RPC
      const v1Outputs = requestedOutputs.map((o: string) =>
        o === "OUTPUT_TYPE_SC_GENE_EXPRESSION" ? "OUTPUT_TYPE_RNA_SEQ" : o
      );
      const v1Req = {
        interval: parsedInterval,
        variant: parsedVariant,
        organism: "ORGANISM_HOMO_SAPIENS",
        requested_outputs: v1Outputs,
        ontology_terms: ontologyTermsV1,
      };

      const v1Collected: { referenceOutputs: any[]; alternateOutputs: any[] } = await new Promise((resolve, reject) => {
        const refOutputs: any[] = [];
        const altOutputs: any[] = [];
        const stream = v1Client.PredictVariant(metadata, { deadline: Date.now() + 45000 });
        stream.on("data", (msg: any) => {
          if (msg?.reference_output) refOutputs.push(summarizeOutput(msg.reference_output));
          if (msg?.alternate_output) altOutputs.push(summarizeOutput(msg.alternate_output));
        });
        stream.on("error", (err: any) => reject(err));
        stream.on("end", () => resolve({ referenceOutputs: refOutputs, alternateOutputs: altOutputs }));
        stream.write(v1Req);
        stream.end();
      });

      return res.status(200).json({
        endpointUsed: "gRPC dns:///gdmscience.googleapis.com:443 (DnaModelService.PredictVariant)",
        payload: {
          interval: `${parsedInterval.chromosome}:${parsedInterval.start}-${parsedInterval.end}`,
          variant,
          tissues: requestedTissues,
          outputs: v1Outputs,
          model: "alphagenome-1",
        },
        prediction: v1Collected,
      });
    } catch (err: any) {
      const grpcCode = err?.code;
      const details = String(err?.details || err?.message || "AlphaGenome gRPC call failed");
      const isBadKey =
        grpcCode === grpc.status.UNAUTHENTICATED ||
        /API key not valid|API_KEY_INVALID|unauthenticated/i.test(details);
      const httpStatus = isBadKey
        ? 401
        : grpcCode === grpc.status.PERMISSION_DENIED
          ? 403
          : grpcCode === grpc.status.RESOURCE_EXHAUSTED
            ? 429
            : grpcCode === grpc.status.INVALID_ARGUMENT
              ? 400
              : 502;

      console.warn(`[AlphaGenome-gRPC] Error (grpc=${grpcCode}, http=${httpStatus}):`, details);
      return res.status(httpStatus).json({
        error: isBadKey
          ? "مفتاح AlphaGenome API غير صالح أو منتهي الصلاحية. يرجى الحصول على مفتاح صالح من https://deepmind.google.com/science/alphagenome وإدخاله في ALPHAGENOME_API_KEY."
          : details,
        grpcCode,
      });
    }
  });

  // AlphaFold DB API Proxy (https://alphafold.ebi.ac.uk/api/prediction/{uniprotId})
  app.post("/api/alphafold/prediction", async (req, res) => {
    const rawInput = String(req.body?.uniprotId || req.body?.query || "").trim();
    if (!rawInput) {
      return res.status(400).json({ error: "يرجى إدخال معرف UniProt (مثل P00520 أو P04637) أو رمز الجين (مثل TP53)." });
    }

    const browserHeaders = {
      Accept: "application/json",
      "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    };

    try {
      let uniprotId = rawInput.toUpperCase();
      const isUniProtAccession = /^[OPQ][0-9][A-Z0-9]{3}[0-9]$|^[A-NR-Z][0-9]([A-Z][A-Z0-9]{2}[0-9]){1,2}$/i.test(uniprotId);

      // If the user typed a gene name (e.g., TP53, BRAF, BRCA1), resolve reviewed human UniProt accession automatically
      if (!isUniProtAccession) {
        const lookupUrl = `https://rest.uniprot.org/uniprotkb/search?query=gene_exact:${encodeURIComponent(rawInput)}+AND+organism_id:9606+AND+reviewed:true&format=json&size=1`;
        const lookupRes = await fetch(lookupUrl, { headers: browserHeaders, signal: AbortSignal.timeout(10000) });
        if (lookupRes.ok) {
          const lookupData: any = await lookupRes.json();
          const resolvedAcc = lookupData?.results?.[0]?.primaryAccession;
          if (resolvedAcc) {
            uniprotId = resolvedAcc;
          }
        }
      }

      const apiUrl = `https://alphafold.ebi.ac.uk/api/prediction/${encodeURIComponent(uniprotId)}`;
      console.log(`[AlphaFold-DB] Fetching ${apiUrl}`);
      const afRes = await fetch(apiUrl, { headers: browserHeaders, signal: AbortSignal.timeout(15000) });

      if (!afRes.ok) {
        const errText = await afRes.text().catch(() => "");
        return res.status(afRes.status).json({
          error: afRes.status === 404
            ? `لم يتم العثور على بنية بروتينية للمعرّف "${uniprotId}" في AlphaFold DB.`
            : `خطأ من AlphaFold DB (${afRes.status}): ${errText.slice(0, 180)}`,
        });
      }

      const rawList: any = await afRes.json();
      if (!Array.isArray(rawList) || rawList.length === 0) {
        return res.status(404).json({ error: `لا توجد بيانات تنبؤ للمعرّف ${uniprotId}.` });
      }

      const entry = rawList[0];
      return res.status(200).json({
        endpointUsed: apiUrl,
        uniprotId: entry.uniprotAccession || uniprotId,
        entryId: entry.entryId || entry.modelEntityId,
        gene: entry.gene || rawInput,
        organism: entry.organismScientificName || entry.organismCommonName || "—",
        proteinName: entry.uniprotDescription || entry.uniprotId || uniprotId,
        sequenceLength: entry.uniprotEnd ? Number(entry.uniprotEnd) - Number(entry.uniprotStart || 1) + 1 : undefined,
        meanPlddt: entry.globalMetricValue,
        confidenceBreakdown: {
          veryHigh: entry.fractionPlddtVeryHigh,
          confident: entry.fractionPlddtConfident,
          low: entry.fractionPlddtLow,
          veryLow: entry.fractionPlddtVeryLow,
        },
        toolUsed: entry.toolUsed || "AlphaFold Monomer",
        modelCreatedDate: entry.modelCreatedDate,
        files: {
          pdbUrl: entry.pdbUrl,
          cifUrl: entry.cifUrl,
          bcifUrl: entry.bcifUrl,
          paeDocUrl: entry.paeDocUrl,
          paeImageUrl: entry.paeImageUrl,
        },
        rawEntry: entry,
      });
    } catch (err: any) {
      console.warn("[AlphaFold-DB] Error:", err?.message || err);
      return res.status(502).json({ error: err?.message || "تعذر الاتصال بقاعدة بيانات AlphaFold DB." });
    }
  });

  // AlphaMissense via Ensembl VEP REST API (https://rest.ensembl.org/vep/human/...?AlphaMissense=1)
  app.post("/api/alphamissense/predict", async (req, res) => {
    const rawVariant = String(req.body?.variant || "").trim();
    if (!rawVariant) {
      return res.status(400).json({ error: "يرجى إدخال المتغير (مثال: chr7:140753336:A>T أو rs113488022 أو ENST00000288602.11:c.1799T>A)." });
    }

    try {
      let targetUrl = "";
      const coordMatch = rawVariant.match(/^(?:chr)?([0-9XYMT]+):(\d+):([ACGTN]+)>([ACGTN]+)$/i);
      const rsMatch = rawVariant.match(/^(rs\d+)$/i);

      if (coordMatch) {
        const chr = coordMatch[1].toUpperCase();
        const pos = Number(coordMatch[2]);
        const alt = coordMatch[4].toUpperCase();
        targetUrl = `https://rest.ensembl.org/vep/human/region/${chr}:${pos}-${pos}:1/${alt}?AlphaMissense=1`;
      } else if (rsMatch) {
        targetUrl = `https://rest.ensembl.org/vep/human/id/${encodeURIComponent(rsMatch[1])}?AlphaMissense=1`;
      } else {
        targetUrl = `https://rest.ensembl.org/vep/human/hgvs/${encodeURIComponent(rawVariant)}?AlphaMissense=1`;
      }

      console.log(`[AlphaMissense-VEP] Querying ${targetUrl}`);
      const vepRes = await fetch(targetUrl, {
        headers: {
          Accept: "application/json",
          "User-Agent": "MidadAlRahman-BioLab/1.0",
        },
        signal: AbortSignal.timeout(18000),
      });

      const vepText = await vepRes.text();
      let vepData: any;
      try {
        vepData = JSON.parse(vepText);
      } catch {
        return res.status(vepRes.status || 502).json({ error: `استجابة غير صالحة من Ensembl VEP (${vepRes.status})` });
      }

      if (!vepRes.ok) {
        return res.status(vepRes.status).json({
          error: vepData?.error || `فشل استعلام Ensembl VEP (${vepRes.status})`,
          endpointUsed: targetUrl,
        });
      }

      const firstHit = Array.isArray(vepData) ? vepData[0] : vepData;
      const transcripts = Array.isArray(firstHit?.transcript_consequences)
        ? firstHit.transcript_consequences
        : [];

      const alphaMissenseHits = transcripts
        .filter((t: any) => t?.alphamissense)
        .map((t: any) => ({
          geneSymbol: t.gene_symbol,
          geneId: t.gene_id,
          transcriptId: t.transcript_id,
          aminoAcids: t.amino_acids,
          proteinPosition: t.protein_start,
          codons: t.codons,
          impact: t.impact,
          consequences: t.consequence_terms,
          amPathogenicity: t.alphamissense?.am_pathogenicity,
          amClass: t.alphamissense?.am_class,
          siftPrediction: t.sift_prediction,
          siftScore: t.sift_score,
          polyphenPrediction: t.polyphen_prediction,
          polyphenScore: t.polyphen_score,
        }));

      return res.status(200).json({
        endpointUsed: targetUrl,
        variant: rawVariant,
        assembly: firstHit?.assembly_name || "GRCh38",
        chromosome: firstHit?.seq_region_name,
        position: firstHit?.start,
        alleleString: firstHit?.allele_string,
        mostSevereConsequence: firstHit?.most_severe_consequence,
        alphaMissenseCount: alphaMissenseHits.length,
        predictions: alphaMissenseHits,
        allConsequencesCount: transcripts.length,
      });
    } catch (err: any) {
      console.warn("[AlphaMissense-VEP] Error/Timeout:", err?.message || err);
      return res.status(502).json({
        error: err?.message || "تعذر الاتصال بخدمة Ensembl VEP AlphaMissense حالياً. يرجى المحاولة لاحقاً.",
        variant: rawVariant,
      });
    }
  });

  // Google Cloud Vertex AI Medical Endpoint Proxy (MedLM / Med-PaLM 2 / MedGemma + HF + Bearer public fallback)
  app.post("/api/vertex/predict", async (req, res) => {
    const {
      model = "medlm-medium",
      messages,
      prompt,
      projectId,
      location = "us-central1",
      accessToken,
      enableWebSearch,
      enableDeepThinking,
      temperature = 0.2,
      maxOutputTokens,
    } = req.body || {};

    const finalProjectId = cleanOptionalParam(projectId) || cleanOptionalParam(process.env.VERTEX_PROJECT_ID);
    const finalLocation = String(location || process.env.VERTEX_LOCATION || "us-central1").trim();
    const finalToken =
      getEnvKey(accessToken) ||
      getEnvKey(extractBearerToken(req.headers.authorization)) ||
      getEnvKey(process.env.VERTEX_ACCESS_TOKEN) ||
      getEnvKey(process.env.GOOGLE_CLOUD_ACCESS_TOKEN);

    if (!finalProjectId || !finalToken) {
      const safeMsgs = Array.isArray(messages) ? messages : [{ role: "user", content: String(prompt || "") }];
      const medName = String(model || "medlm-medium").trim();
      const { key: hfKey, source: hfSource } = resolveProviderApiKey("huggingface");

      // If HF key exists for MedGemma/TxGemma, route through Hugging Face Router first
      if (hfKey && /^(google\/)?(medgemma|txgemma)/i.test(medName)) {
        try {
          const hfModel = medName.startsWith("google/") ? medName : `google/${medName}`;
          const hfRes = await callOpenAICompatible(
            "https://router.huggingface.co/v1/chat/completions",
            {
              "Content-Type": "application/json",
              Authorization: `Bearer ${hfKey}`,
            },
            {
              model: hfModel,
              messages: safeMsgs,
              temperature,
              ...(Number(maxOutputTokens) > 0 ? { max_tokens: Number(maxOutputTokens) } : {}),
            }
          );
          if (hfRes.ok && hfRes.data?.choices?.[0]?.message?.content) {
            const extracted = extractThinkingAndContent(
              String(hfRes.data.choices[0].message.content),
              String(hfRes.data.choices[0].message.reasoning_content || "")
            );
            return res.status(200).json({
              endpointUsed: "https://router.huggingface.co/v1/chat/completions",
              authSource: hfSource,
              model: hfModel,
              content: extracted.content || String(hfRes.data.choices[0].message.content),
              thinking: extracted.thinking || undefined,
            });
          }
        } catch (hfErr) {
          console.warn("[Vertex->HF] Fallback to public inference:", (hfErr as any)?.message || hfErr);
        }
      }

      // Keyless Bearer public medical inference fallback
      const medSysNote = `أنت مساعد طبي وعلمي متخصص يعمل ضمن وضع ${medName}. قدّم إجابة علمية وسريرية دقيقة باللغة العربية مع ذكر التنبيه الطبي المتزن عند الحاجة.`;
      const enrichedMsgs = safeMsgs.some((m: any) => m.role === "system")
        ? safeMsgs
        : [{ role: "system", content: medSysNote }, ...safeMsgs];

      const keylessRes = await callKeylessPublicChat({
        requestedProvider: "deepmind_med",
        requestedModel: medName,
        messages: enrichedMsgs,
        temperature,
        max_tokens: maxOutputTokens,
        enableWebSearch: !!enableWebSearch,
        enableDeepThinking: !!enableDeepThinking,
      });
      if (!keylessRes.ok) {
        return res.status(keylessRes.status || 503).json({
          error: keylessRes.data?.error?.message || "تعذر الاتصال بالبوابة الطبية العامة مؤقتاً.",
        });
      }
      return res.status(200).json({
        endpointUsed: "Keyless Public Medical Inference (Bearer public)",
        authSource: "public",
        model: `${medName} (public)`,
        content: keylessRes.data?.choices?.[0]?.message?.content || "",
        thinking: keylessRes.thinking || undefined,
        sources: keylessRes.sources,
        searchQueries: keylessRes.searchQueries,
      });
    }

    try {
      const safeMessages = Array.isArray(messages) ? messages : [{ role: "user", content: String(prompt || "") }];
      const lastUserText = [...safeMessages].reverse().find((m: any) => m.role === "user")?.content || "";
      let webSources: WebSearchResult[] = [];
      let searchQueries: string[] = [];

      if (enableWebSearch && lastUserText) {
        const searchOutcome = await performWebSearch(String(lastUserText));
        webSources = searchOutcome.results;
        if (searchOutcome.query) searchQueries.push(searchOutcome.query);
      }

      const webContext = webSources.length > 0
        ? `\n\n=== نتائج بحث الويب الحية ===\n${webSources.map((s, i) => `[${i + 1}] ${s.title} (${s.url}): ${s.snippet}`).join("\n")}\nاستعن بهذه المراجع الموثقة في إجابتك.`
        : "";
      const thinkDirective = enableDeepThinking
        ? "\nفكّر بمنهجية سريرية وعلمية عميقة خطوة بخطوة قبل عرض التوصية النهائية، ويمكنك وضع خطوات التحليل داخل <think>...</think> ثم الخلاصة النهائية."
        : "";

      const cleanModel = String(model || "medlm-medium").replace(/^google\//, "").trim();
      const isMedLM = /^medlm|^med-palm/i.test(cleanModel);

      if (isMedLM) {
        const vertexModel = cleanModel === "med-palm-2" ? "medlm-medium" : cleanModel;
        const url = `https://${finalLocation}-aiplatform.googleapis.com/v1/projects/${encodeURIComponent(finalProjectId)}/locations/${encodeURIComponent(finalLocation)}/publishers/google/models/${encodeURIComponent(vertexModel)}:predict`;
        const fullPrompt = `${safeMessages.map((m: any) => `${m.role === "system" ? "System" : m.role === "assistant" ? "Assistant" : "User"}: ${m.content}`).join("\n\n")}${webContext}${thinkDirective}`;

        const vRes = await fetch(url, {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            Authorization: `Bearer ${finalToken}`,
          },
          body: JSON.stringify({
            instances: [{ prompt: fullPrompt }],
            parameters: { temperature, ...(Number(maxOutputTokens) > 0 ? { maxOutputTokens: Number(maxOutputTokens) } : {}) },
          }),
        });

        const vData: any = await vRes.json().catch(() => ({}));
        if (!vRes.ok) {
          return res.status(vRes.status).json({
            error: vData?.error?.message || `خطأ من Vertex AI (${vRes.status})`,
            endpointUsed: url,
          });
        }

        const rawContent = vData?.predictions?.[0]?.content || vData?.predictions?.[0]?.text || JSON.stringify(vData?.predictions?.[0] || "");
        const extracted = extractThinkingAndContent(String(rawContent));
        return res.status(200).json({
          endpointUsed: url,
          model: vertexModel,
          content: extracted.content || String(rawContent),
          thinking: extracted.thinking || undefined,
          sources: webSources.length > 0 ? webSources : undefined,
          searchQueries: searchQueries.length > 0 ? searchQueries : undefined,
        });
      }

      // Vertex AI generateContent (e.g., medgemma)
      const url = `https://${finalLocation}-aiplatform.googleapis.com/v1/projects/${encodeURIComponent(finalProjectId)}/locations/${encodeURIComponent(finalLocation)}/publishers/google/models/${encodeURIComponent(cleanModel)}:generateContent`;
      const contents = safeMessages
        .filter((m: any) => m.role !== "system")
        .map((m: any) => ({
          role: m.role === "assistant" ? "model" : "user",
          parts: [{ text: `${m.content}${webContext}${thinkDirective}` }],
        }));

      const vRes = await fetch(url, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${finalToken}`,
        },
        body: JSON.stringify({
          contents,
          generationConfig: { temperature, ...(Number(maxOutputTokens) > 0 ? { maxOutputTokens: Number(maxOutputTokens) } : {}) },
        }),
      });

      const vData: any = await vRes.json().catch(() => ({}));
      if (!vRes.ok) {
        return res.status(vRes.status).json({
          error: vData?.error?.message || `خطأ من Vertex AI (${vRes.status})`,
          endpointUsed: url,
        });
      }

      const rawText = vData?.candidates?.[0]?.content?.parts?.map((p: any) => p?.text || "").join("") || "";
      const extracted = extractThinkingAndContent(rawText);
      return res.status(200).json({
        endpointUsed: url,
        model: cleanModel,
        content: extracted.content || rawText,
        thinking: extracted.thinking || undefined,
        sources: webSources.length > 0 ? webSources : undefined,
        searchQueries: searchQueries.length > 0 ? searchQueries : undefined,
      });
    } catch (err: any) {
      return res.status(502).json({ error: err?.message || "فشل الاتصال بنقطة نهاية Vertex AI." });
    }
  });

  const OPENCODE_CURATED_MODELS = [
    "big-pickle",
    "nemotron-3.5-lightning-free",
    "flint-40b-free",
    "nemotron-3.5-super-vl-free",
    "beam-free",
    "deepseek-v4.1-flash-free",
    "seaglass-alpha-free",
    "hy4-flash-free",
    "iceman-free",
    "mimo-v2.6-flash-free",
    "tidepool-alpha-free",
    "deepseek-v4.1-flash",
    "deepseek-v4-pro",
    "glm-5.3",
    "glm-5.3-flash",
    "kimi-k2.7-code",
    "kimi-k3",
    "minimax-m2.5",
    "minimax-m2.7",
    "minimax-m3",
    "mistral-large-4",
    "qwen3.5-plus",
    "qwen3.6-plus",
    "qwen3.8-flash",
    "qwen3.8-max",
    "claude-sonnet-4-6",
    "claude-sonnet-5",
    "claude-sonnet-5-5",
    "claude-opus-4-7",
    "claude-opus-4-8",
    "claude-opus-5",
    "claude-opus-5-5",
    "claude-haiku-4-5",
    "claude-haiku-5-5",
    "claude-fable-5",
    "claude-fable-5-1",
    "claude-fable-5-2",
    "gpt-5",
    "gpt-5-codex",
    "gpt-5-nano",
    "gpt-5.1",
    "gpt-5.2",
    "gpt-5.3-codex",
    "gpt-5.4",
    "gpt-5.4-mini",
    "gpt-5.4-nano",
    "gpt-5.4-pro",
    "gpt-5.5",
    "gpt-5.5-pro",
    "gpt-5.6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-6-astra",
    "gpt-6-sol",
    "gpt-6.1-sol",
    "gpt-6-luna",
    "gpt-6.2-sol",
    "gpt-6.2-astra",
    "grok-4.5",
    "grok-4.6",
    "grok-4.7",
    "grok-build-0.1",
    "muse-spark-1.2",
    "muse-spark-1.3",
    "muse-wonder-1.0",
    "muse-ember-1.0",
  ];

  interface OpenCodeModelMeta {
    id: string;
    recommendedApi: "chat-completions" | "responses" | "messages";
    baseUrl: string;
    goBaseUrl?: string;
    isFree?: boolean;
  }

  let openCodeCatalogCache: { expiresAt: number; map: Map<string, OpenCodeModelMeta>; list: string[] } | null = null;

  async function refreshOpenCodeCatalog(force = false): Promise<{ map: Map<string, OpenCodeModelMeta>; list: string[] }> {
    if (!force && openCodeCatalogCache && Date.now() < openCodeCatalogCache.expiresAt) {
      return openCodeCatalogCache;
    }

    const map = new Map<string, OpenCodeModelMeta>();
    for (const id of OPENCODE_CURATED_MODELS) {
      let recommendedApi: OpenCodeModelMeta["recommendedApi"] = "chat-completions";
      let baseUrl = "https://opencode.ai/inference/openai/v1";
      if (id.startsWith("claude-") || /^qwen3\.(5|6)-plus$|^qwen3\.8-flash$/.test(id)) {
        recommendedApi = "messages";
        baseUrl = "https://opencode.ai/inference/anthropic/v1";
      } else if (id.startsWith("gpt-") || id.startsWith("grok-") || id.startsWith("muse-")) {
        recommendedApi = "responses";
        baseUrl = "https://opencode.ai/inference/openai/v1";
      }
      const isFree = id === "big-pickle" || id.endsWith("-free");
      map.set(id, { id, recommendedApi, baseUrl, isFree });
    }

    let orderedList = [...OPENCODE_CURATED_MODELS];
    try {
      const [zenResult, goResult] = await Promise.allSettled([
        (async () => {
          let r = await fetch("https://opencode.ai/inference/v1/models", { signal: AbortSignal.timeout(8000) });
          if (!r.ok) {
            r = await fetch("https://opencode.ai/zen/v1/models", { signal: AbortSignal.timeout(8000) });
          }
          return r.ok ? await r.json() : null;
        })(),
        (async () => {
          const r = await fetch("https://opencode.ai/inference/go/v1/models", { signal: AbortSignal.timeout(8000) });
          return r.ok ? await r.json() : null;
        })(),
      ]);

      const goModelsMap = new Map<string, { rec: OpenCodeModelMeta["recommendedApi"]; goBaseUrl: string }>();
      if (goResult.status === "fulfilled" && Array.isArray(goResult.value?.data)) {
        for (const item of goResult.value.data) {
          const id = typeof item?.id === "string" ? item.id.trim() : "";
          if (!id) continue;
          const rawRec = item?.recommended_api;
          const rec: OpenCodeModelMeta["recommendedApi"] =
            rawRec === "responses" || rawRec === "messages" ? rawRec : "chat-completions";
          const rawGoUrl = item?.api?.[rawRec]?.base_url || item?.api?.[rec]?.base_url;
          const goBaseUrl =
            typeof rawGoUrl === "string" && rawGoUrl.startsWith("https://opencode.ai/")
              ? rawGoUrl.replace(/\/+$/, "")
              : rec === "messages"
                ? "https://opencode.ai/inference/go/anthropic/v1"
                : "https://opencode.ai/inference/go/openai/v1";
          goModelsMap.set(id, { rec, goBaseUrl });
        }
      }

      const zenJson: any = zenResult.status === "fulfilled" ? zenResult.value : null;
      const rawModels = Array.isArray(zenJson?.data) ? zenJson.data : [];
      const liveIds: string[] = [];
      for (const item of rawModels) {
        const id = typeof item?.id === "string" ? item.id.trim() : "";
        if (!id) continue;

        const rawRec = item?.recommended_api;
        const rec: OpenCodeModelMeta["recommendedApi"] =
          rawRec === "responses" || rawRec === "messages" ? rawRec : "chat-completions";
        const rawBaseUrl = item?.api?.[rawRec]?.base_url || item?.api?.[rec]?.base_url;
        const safeBaseUrl =
          typeof rawBaseUrl === "string" && rawBaseUrl.startsWith("https://opencode.ai/")
            ? rawBaseUrl.replace(/\/+$/, "")
            : rec === "messages"
              ? "https://opencode.ai/inference/anthropic/v1"
              : "https://opencode.ai/inference/openai/v1";
        const isFree =
          id === "big-pickle" ||
          id.endsWith("-free") ||
          item?.cost?.text?.input?.price === 0;
        const goMeta = goModelsMap.get(id);

        map.set(id, {
          id,
          recommendedApi: rec,
          baseUrl: safeBaseUrl,
          goBaseUrl: goMeta?.goBaseUrl,
          isFree,
        });
        liveIds.push(id);
      }

      for (const [id, goMeta] of goModelsMap.entries()) {
        if (!map.has(id)) {
          map.set(id, {
            id,
            recommendedApi: goMeta.rec,
            baseUrl: goMeta.goBaseUrl,
            goBaseUrl: goMeta.goBaseUrl,
            isFree: id.endsWith("-free"),
          });
        }
        if (!liveIds.includes(id)) {
          liveIds.push(id);
        }
      }

      if (liveIds.length > 0) {
        const allIds = Array.from(new Set([...liveIds, ...OPENCODE_CURATED_MODELS]));
        const freeAndBuild = allIds.filter((id) => id === "big-pickle" || id.endsWith("-free") || map.get(id)?.isFree);
        const others = allIds.filter((id) => !freeAndBuild.includes(id)).sort();
        const sortedBuild = [
          ...(freeAndBuild.includes("big-pickle") ? ["big-pickle"] : []),
          ...freeAndBuild.filter((id) => id !== "big-pickle").sort(),
        ];
        orderedList = Array.from(new Set([...sortedBuild, ...others]));
      }
    } catch (e) {
      console.warn("[OpenCode] Failed to refresh live models catalog:", (e as any)?.message || e);
    }

    openCodeCatalogCache = {
      expiresAt: Date.now() + 10 * 60 * 1000,
      map,
      list: orderedList,
    };
    return openCodeCatalogCache;
  }

  async function getOpenCodeChatModels(force = false): Promise<string[]> {
    const { list } = await refreshOpenCodeCatalog(force);
    return list;
  }

  function normalizeCustomOpenCodeBaseUrl(rawUrl: string | undefined): string | undefined {
    if (!rawUrl || typeof rawUrl !== "string") return undefined;
    let trimmed = rawUrl.trim();
    if ((trimmed.startsWith('"') && trimmed.endsWith('"')) || (trimmed.startsWith("'") && trimmed.endsWith("'"))) {
      trimmed = trimmed.slice(1, -1).trim();
    }
    if (!trimmed || trimmed.startsWith("YOUR_") || trimmed.startsWith("MY_")) return undefined;
    try {
      const parsed = new URL(trimmed);
      if (parsed.protocol !== "https:" && parsed.protocol !== "http:") return undefined;
      const hostLower = parsed.hostname.toLowerCase();
      if (
        hostLower === "opencode.ai" ||
        hostLower.endsWith(".opencode.ai") ||
        hostLower === "169.254.169.254" ||
        hostLower.startsWith("169.254.") ||
        hostLower === "metadata.google.internal"
      ) {
        return undefined;
      }
      const cleanPath = parsed.pathname.replace(/\/+$/, "");
      if (!cleanPath || cleanPath === "/") {
        return `${parsed.origin}/v1`;
      }
      return `${parsed.origin}${cleanPath}`;
    } catch {
      return undefined;
    }
  }

  const OPENCODE_CONSOLE_SERVER = "https://opencode.ai/console";
  const OPENCODE_OAUTH_CLIENT_ID = "opencode-cli";
  const OPENCODE_OAUTH_METHOD_ID = "device";
  const OPENCODE_USER_AGENT = "opencode/latest/2.4.0/opencode";

  interface OpenCodeOAuthRecord {
    type: "oauth";
    methodID?: string;
    access: string;
    refresh: string;
    expires: number;
    metadata?: {
      server?: string;
      accountID?: string;
      email?: string;
      orgID?: string;
      orgName?: string;
    };
  }

  interface PendingOpenCodeOAuthFlow {
    deviceCode: string;
    userCode: string;
    verificationUri: string;
    verificationUriComplete: string;
    server: string;
    intervalSec: number;
    expiresAt: number;
  }

  interface OpenCodeQuotaState {
    responding: boolean;
    status: "active" | "quota_exhausted" | "insufficient_balance" | "auth_error" | "error";
    model: string;
    authSource: string;
    checkedAt: number;
    httpStatus: number;
    errorType?: string | null;
    message: string;
    replyPreview?: string | null;
    retryAfterSec?: number | null;
    renewsAt: number;
    renewsAtIso: string;
  }

  let openCodeOAuthMemory: OpenCodeOAuthRecord | null = null;
  let openCodeOAuthClearedExplicitly = false;
  let openCodeManualApiKey: string | null = null;
  let openCodeManualApiKeyClearedExplicitly = false;
  let lastOpenCodeQuotaState: OpenCodeQuotaState | null = null;
  const pendingOpenCodeOAuthFlows = new Map<string, PendingOpenCodeOAuthFlow>();

  function readOpenCodeApiKeyRecord(): string | null {
    if (openCodeManualApiKey) return openCodeManualApiKey;
    if (openCodeManualApiKeyClearedExplicitly) return null;
    const { candidates } = getOpenCodeAuthPaths();
    for (const authPath of candidates) {
      try {
        if (!fs.existsSync(authPath)) continue;
        const parsed = JSON.parse(fs.readFileSync(authPath, "utf-8"));
        const entry = parsed?.opencode;
        if (entry && entry.type === "api" && typeof entry.key === "string" && entry.key.trim()) {
          const valid = getEnvKey(entry.key.trim());
          if (valid) {
            openCodeManualApiKey = valid;
            return valid;
          }
        }
      } catch {
        // Ignore malformed auth.json
      }
    }
    return null;
  }

  function writeOpenCodeApiKeyRecord(apiKey: string): boolean {
    openCodeManualApiKey = apiKey;
    openCodeManualApiKeyClearedExplicitly = false;
    openCodeOAuthMemory = null;
    openCodeOAuthClearedExplicitly = true;
    const { primaryPath } = getOpenCodeAuthPaths();
    try {
      const dir = path.dirname(primaryPath);
      fs.mkdirSync(dir, { recursive: true, mode: 0o700 });
      let existing: Record<string, any> = {};
      if (fs.existsSync(primaryPath)) {
        try {
          const parsed = JSON.parse(fs.readFileSync(primaryPath, "utf-8"));
          if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
            existing = parsed;
          }
        } catch {
          existing = {};
        }
      }
      existing.opencode = { type: "api", key: apiKey };
      fs.writeFileSync(primaryPath, JSON.stringify(existing, null, 2), { mode: 0o600 });
      return true;
    } catch (err: any) {
      console.warn("[OpenCode API Key] Failed to persist auth.json (using in-memory session):", err?.message || err);
      return false;
    }
  }

  function clearOpenCodeApiKeyRecord(): void {
    openCodeManualApiKey = null;
    openCodeManualApiKeyClearedExplicitly = true;
    const { candidates } = getOpenCodeAuthPaths();
    for (const authPath of candidates) {
      try {
        if (!fs.existsSync(authPath)) continue;
        const parsed = JSON.parse(fs.readFileSync(authPath, "utf-8"));
        if (parsed && typeof parsed === "object" && parsed.opencode?.type === "api") {
          delete parsed.opencode;
          fs.writeFileSync(authPath, JSON.stringify(parsed, null, 2), { mode: 0o600 });
        }
      } catch {
        // Ignore read-only or malformed paths
      }
    }
  }

  function computeOpenCodeRenewWindow(serverDateMs?: number, retryAfterSec?: number): {
    renewsAt: number;
    renewsAtIso: string;
    remainingSec: number;
  } {
    const baseMs = typeof serverDateMs === "number" && Number.isFinite(serverDateMs) ? serverDateMs : Date.now();
    if (typeof retryAfterSec === "number" && Number.isFinite(retryAfterSec) && retryAfterSec > 0) {
      const targetMs = baseMs + retryAfterSec * 1000;
      const renewsAt = Math.round(targetMs / 1000) * 1000;
      return {
        renewsAt,
        renewsAtIso: new Date(renewsAt).toISOString(),
        remainingSec: Math.max(1, Math.round((renewsAt - Date.now()) / 1000)),
      };
    }
    const d = new Date(baseMs);
    const renewsAt = Date.UTC(d.getUTCFullYear(), d.getUTCMonth(), d.getUTCDate() + 1, 0, 0, 0, 0);
    return {
      renewsAt,
      renewsAtIso: new Date(renewsAt).toISOString(),
      remainingSec: Math.max(1, Math.round((renewsAt - Date.now()) / 1000)),
    };
  }

  function formatOpenCodeRemainingArabic(remainingSec?: number | null): string {
    if (typeof remainingSec !== "number" || !Number.isFinite(remainingSec) || remainingSec <= 0) return "";
    const hrs = Math.floor(remainingSec / 3600);
    const mins = Math.floor((remainingSec % 3600) / 60);
    if (hrs > 0) return `بعد نحو ${hrs} ساعة و${mins} دقيقة`;
    return `بعد نحو ${Math.max(1, mins)} دقيقة`;
  }

  function buildOpenCodeHeaders(authToken: string, orgId?: string): Record<string, string> {
    const sessionAlphabet = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    const stamp = BigInt(Date.now()) * 0x1000n + BigInt(Math.floor(Math.random() * 4095) + 1);
    const masked = ~stamp;
    const hexStamp = Array.from({ length: 6 }, (_, i) =>
      Number((masked >> BigInt(40 - 8 * i)) & 0xffn).toString(16).padStart(2, "0")
    ).join("");
    const randTail = Array.from(crypto.randomBytes(14), (b) => sessionAlphabet[b % 62]).join("");
    const sessionId = `ses_${hexStamp}${randTail}`;
    const projectHash = crypto.createHash("sha1").update(`directory:${process.cwd()}`).digest("hex");
    const reqId = `req_${crypto.randomBytes(6).toString("hex")}`;
    const headers: Record<string, string> = {
      "Content-Type": "application/json",
      "Authorization": `Bearer ${authToken}`,
      "User-Agent": OPENCODE_USER_AGENT,
      "x-opencode-client": "opencode",
      "x-opencode-project": projectHash,
      "x-opencode-session": sessionId,
      "x-opencode-session-id": sessionId,
      "x-session-affinity": sessionId,
      "X-Session-Id": sessionId,
      "x-opencode-request": reqId,
    };
    if (orgId) {
      headers["x-org-id"] = orgId;
      headers["x-opencode-org-id"] = orgId;
    }
    return headers;
  }

  function getOpenCodeAuthPaths() {
    const home = os.homedir();
    const xdgData = process.env.XDG_DATA_HOME || path.join(home, ".local", "share");
    const winLocalAppData = process.env.LOCALAPPDATA;
    const winAppData = process.env.APPDATA;
    const primaryPath = path.join(xdgData, "opencode", "auth.json");
    const candidates = Array.from(
      new Set(
        [
          primaryPath,
          "/data/data/com.termux/files/home/.local/share/opencode/auth.json",
          ...(winLocalAppData ? [path.join(winLocalAppData, "opencode", "auth.json")] : []),
          ...(winAppData ? [path.join(winAppData, "opencode", "auth.json")] : []),
        ].filter(Boolean)
      )
    );
    return { primaryPath, candidates };
  }

  function normalizeOpenCodeConsoleServer(rawServer?: string): string {
    if (!rawServer || typeof rawServer !== "string") return OPENCODE_CONSOLE_SERVER;
    const cleaned = rawServer
      .trim()
      .replace(/^https:\/\/console\.opencode\.ai(?=\/|$)/, OPENCODE_CONSOLE_SERVER);
    try {
      const u = new URL(cleaned);
      if (u.protocol === "https:" && u.hostname === "opencode.ai" && u.pathname.startsWith("/console")) {
        return `${u.origin}${u.pathname.replace(/\/+$/, "")}`;
      }
    } catch {
      // ignore invalid
    }
    return OPENCODE_CONSOLE_SERVER;
  }

  function readOpenCodeOAuthRecord(): OpenCodeOAuthRecord | null {
    if (openCodeOAuthMemory && openCodeOAuthMemory.access) {
      return openCodeOAuthMemory;
    }
    if (openCodeOAuthClearedExplicitly) return null;
    const { candidates } = getOpenCodeAuthPaths();
    for (const authPath of candidates) {
      try {
        if (!fs.existsSync(authPath)) continue;
        const parsed = JSON.parse(fs.readFileSync(authPath, "utf-8"));
        const entry = parsed?.opencode;
        if (entry && entry.type === "oauth" && typeof entry.access === "string" && entry.access.trim()) {
          const rec: OpenCodeOAuthRecord = {
            type: "oauth",
            methodID: typeof entry.methodID === "string" ? entry.methodID : OPENCODE_OAUTH_METHOD_ID,
            access: entry.access.trim(),
            refresh: typeof entry.refresh === "string" ? entry.refresh.trim() : "",
            expires: typeof entry.expires === "number" ? entry.expires : 0,
            metadata: entry.metadata && typeof entry.metadata === "object" ? { ...entry.metadata } : undefined,
          };
          openCodeOAuthMemory = rec;
          return rec;
        }
      } catch {
        // Ignore malformed auth.json
      }
    }
    return null;
  }

  function writeOpenCodeOAuthRecord(record: OpenCodeOAuthRecord): boolean {
    openCodeOAuthMemory = record;
    openCodeOAuthClearedExplicitly = false;
    const { primaryPath } = getOpenCodeAuthPaths();
    try {
      const dir = path.dirname(primaryPath);
      fs.mkdirSync(dir, { recursive: true, mode: 0o700 });
      let existing: Record<string, any> = {};
      if (fs.existsSync(primaryPath)) {
        try {
          const parsed = JSON.parse(fs.readFileSync(primaryPath, "utf-8"));
          if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
            existing = parsed;
          }
        } catch {
          existing = {};
        }
      }
      existing.opencode = record;
      fs.writeFileSync(primaryPath, JSON.stringify(existing, null, 2), { mode: 0o600 });
      return true;
    } catch (err: any) {
      console.warn("[OpenCode OAuth] Failed to persist auth.json (using in-memory session):", err?.message || err);
      return false;
    }
  }

  function clearOpenCodeOAuthRecord(): void {
    openCodeOAuthMemory = null;
    openCodeOAuthClearedExplicitly = true;
    const { candidates } = getOpenCodeAuthPaths();
    for (const authPath of candidates) {
      try {
        if (!fs.existsSync(authPath)) continue;
        const parsed = JSON.parse(fs.readFileSync(authPath, "utf-8"));
        if (parsed && typeof parsed === "object" && parsed.opencode?.type === "oauth") {
          delete parsed.opencode;
          fs.writeFileSync(authPath, JSON.stringify(parsed, null, 2), { mode: 0o600 });
        }
      } catch {
        // Ignore read-only or malformed paths
      }
    }
  }

  async function refreshOpenCodeOAuthIfNeeded(record: OpenCodeOAuthRecord): Promise<OpenCodeOAuthRecord | null> {
    const needsRefresh = typeof record.expires === "number" && record.expires > 0 && record.expires <= Date.now() + 60_000;
    if (!needsRefresh) return record;
    if (!record.refresh) return null;

    const server = normalizeOpenCodeConsoleServer(record.metadata?.server);
    try {
      const resp = await fetch(`${server}/auth/device/token`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "application/json",
          "User-Agent": OPENCODE_USER_AGENT,
        },
        body: JSON.stringify({
          grant_type: "refresh_token",
          refresh_token: record.refresh,
          client_id: OPENCODE_OAUTH_CLIENT_ID,
        }),
        signal: AbortSignal.timeout(15000),
      });

      const bodyText = await resp.text();
      let data: any = null;
      try {
        data = JSON.parse(bodyText);
      } catch {
        data = null;
      }

      if (resp.status === 400 && data?.error === "invalid_grant") {
        clearOpenCodeOAuthRecord();
        return null;
      }
      if (!resp.ok || !data?.access_token) {
        return record.expires > Date.now() ? record : null;
      }

      const updated: OpenCodeOAuthRecord = {
        ...record,
        access: String(data.access_token),
        refresh: typeof data.refresh_token === "string" && data.refresh_token ? data.refresh_token : record.refresh,
        expires: Date.now() + (Number(data.expires_in) || 3600) * 1000,
        metadata: {
          ...record.metadata,
          server,
          ...(typeof data.org_id === "string" && data.org_id ? { orgID: data.org_id } : {}),
        },
      };
      writeOpenCodeOAuthRecord(updated);
      return updated;
    } catch (err: any) {
      console.warn("[OpenCode OAuth] Refresh failed:", err?.message || err);
      return record.expires > Date.now() ? record : null;
    }
  }

  async function resolveOpenCodeRuntimeCredentialAsync(): Promise<{
    apiKey?: string;
    orgId?: string;
    customBaseUrl?: string;
    proxyKey?: string;
    source: "env" | "auth_json" | "opencode_json" | "public";
    isOAuth?: boolean;
    isManualApiKey?: boolean;
    oauthEmail?: string;
    oauthOrgName?: string;
    oauthOrgId?: string;
    oauthExpiresAt?: number;
    hasEnvKey: boolean;
    hasAuthFile: boolean;
    hasConfigFile: boolean;
    disableFreeModels: boolean;
  }> {
    if (!process.env.OPENCODE_API_KEY && !process.env.OPENCODE_ZEN_API_KEY && !process.env.OPENCODE_TOKEN) {
      for (const envFile of [".env", ".env.local"]) {
        const envPath = path.join(process.cwd(), envFile);
        if (fs.existsSync(envPath)) {
          dotenv.config({ path: envPath, override: false });
        }
      }
    }
    const disableFreeModels = ["1", "true"].includes((process.env.OPENCODE_DISABLE_FREE_MODELS || "").toLowerCase());
    const rawExplicitEnv =
      process.env.OPENCODE_API_KEY ||
      process.env.OPENCODE_ZEN_API_KEY ||
      process.env.OPENCODE_TOKEN ||
      process.env.OPENCODE_KEY ||
      process.env.ZEN_API_KEY ||
      "";
    const forceAnonymous =
      ["1", "true"].includes((process.env.OPENCODE_ANONYMOUS || "").toLowerCase()) ||
      ["public", "anonymous", "anon"].includes(rawExplicitEnv.trim().replace(/^['"]|['"]$/g, "").toLowerCase());

    const isIgnoredPlaceholderKey = (val?: string): boolean => {
      if (!val) return true;
      const clean = val.trim().replace(/^['"]|['"]$/g, "").toLowerCase();
      return ["public", "anonymous", "anon", "none", "null", "undefined", "local", "localhost", "free", "keyless", "disabled"].includes(clean);
    };
    const normalizeRealOpenCodeKey = (raw?: string): string | undefined => {
      const k = getEnvKey(raw);
      return k && !isIgnoredPlaceholderKey(k) ? k : undefined;
    };

    const envKey = forceAnonymous
      ? undefined
      : normalizeRealOpenCodeKey(process.env.OPENCODE_API_KEY) ||
        normalizeRealOpenCodeKey(process.env.OPENCODE_ZEN_API_KEY) ||
        normalizeRealOpenCodeKey(process.env.OPENCODE_TOKEN) ||
        normalizeRealOpenCodeKey(process.env.OPENCODE_KEY) ||
        normalizeRealOpenCodeKey(process.env.ZEN_API_KEY);
    const hasEnvKey = !!envKey;

    const home = os.homedir();
    const xdgConfig = process.env.XDG_CONFIG_HOME || path.join(home, ".config");
    const winAppData = process.env.APPDATA;
    const { candidates: authCandidatePaths } = getOpenCodeAuthPaths();

    let authJsonKey: string | undefined;
    let authOrgId: string | undefined;
    let hasAuthFile = false;
    let activeOAuth: OpenCodeOAuthRecord | null = null;
    const manualApiKey = !forceAnonymous ? readOpenCodeApiKeyRecord() : null;

    if (!forceAnonymous && !manualApiKey) {
      const oauthCandidate = readOpenCodeOAuthRecord();
      if (oauthCandidate) {
        hasAuthFile = true;
        activeOAuth = await refreshOpenCodeOAuthIfNeeded(oauthCandidate);
      }
    }

    if (!activeOAuth) {
      for (const authPath of authCandidatePaths) {
        try {
          if (fs.existsSync(authPath)) {
            hasAuthFile = true;
            const parsed = JSON.parse(fs.readFileSync(authPath, "utf-8"));
            const entry = parsed?.opencode || parsed?.["opencode-zen"] || parsed?.zen;
            if (entry?.type !== "oauth") {
              const cand = entry?.key || entry?.token || entry?.apiKey;
              authJsonKey = normalizeRealOpenCodeKey(typeof cand === "string" ? cand : undefined) || authJsonKey;
              const orgCand = entry?.metadata?.orgID;
              if (typeof orgCand === "string" && orgCand.trim()) {
                authOrgId = orgCand.trim();
              }
              if (authJsonKey) break;
            }
          }
        } catch {
          // Ignore malformed auth.json
        }
      }
    }

    // Read baseURL hints from opencode.json if present, but DO NOT enforce config apiKey overrides
    // because the model runs locally through the host (`opencode serve` / public runtime).
    let configCustomBaseUrl: string | undefined;
    let hasConfigFile = false;
    const cfgCandidatePaths = Array.from(
      new Set(
        [
          path.join(process.cwd(), "opencode.json"),
          path.join(xdgConfig, "opencode", "opencode.json"),
          "/data/data/com.termux/files/home/.config/opencode/opencode.json",
          ...(winAppData ? [path.join(winAppData, "opencode", "opencode.json")] : []),
        ].filter(Boolean)
      )
    );
    for (const cfgPath of cfgCandidatePaths) {
      try {
        if (fs.existsSync(cfgPath)) {
          hasConfigFile = true;
          const parsed = JSON.parse(fs.readFileSync(cfgPath, "utf-8"));
          const rawBase =
            parsed?.providers?.opencode?.options?.baseURL ||
            parsed?.providers?.opencode?.baseURL ||
            parsed?.provider?.opencode?.options?.baseURL ||
            parsed?.provider?.opencode?.baseURL ||
            parsed?.providers?.["opencode-zen"]?.options?.baseURL ||
            parsed?.provider?.["opencode-zen"]?.options?.baseURL;
          configCustomBaseUrl = normalizeCustomOpenCodeBaseUrl(rawBase) || configCustomBaseUrl;
        }
      } catch {
        // Ignore malformed config file
      }
    }

    const customBaseUrl =
      normalizeCustomOpenCodeBaseUrl(process.env.OPENCODE_BASE_URL || process.env.OPENCODE_UPSTREAM_URL) ||
      configCustomBaseUrl;
    const rawProxyKey = (process.env.OPENCODE_PROXY_KEY || "").trim().replace(/^['"]|['"]$/g, "");
    const proxyKey = rawProxyKey && !rawProxyKey.startsWith("YOUR_") ? rawProxyKey : undefined;

    if (forceAnonymous) {
      return { apiKey: undefined, customBaseUrl, proxyKey, source: "public", hasEnvKey: false, hasAuthFile, hasConfigFile, disableFreeModels };
    }
    if (manualApiKey) {
      return {
        apiKey: manualApiKey,
        customBaseUrl,
        proxyKey,
        source: "auth_json",
        isManualApiKey: true,
        hasEnvKey,
        hasAuthFile: true,
        hasConfigFile,
        disableFreeModels,
      };
    }
    if (activeOAuth && activeOAuth.access) {
      return {
        apiKey: activeOAuth.access,
        orgId: activeOAuth.metadata?.orgID,
        customBaseUrl,
        proxyKey,
        source: "auth_json",
        isOAuth: true,
        oauthEmail: activeOAuth.metadata?.email,
        oauthOrgName: activeOAuth.metadata?.orgName,
        oauthOrgId: activeOAuth.metadata?.orgID,
        oauthExpiresAt: activeOAuth.expires || undefined,
        hasEnvKey,
        hasAuthFile: true,
        hasConfigFile,
        disableFreeModels,
      };
    }
    if (envKey) {
      return { apiKey: envKey, customBaseUrl, proxyKey, source: "env", hasEnvKey, hasAuthFile, hasConfigFile, disableFreeModels };
    }
    if (authJsonKey) {
      return { apiKey: authJsonKey, orgId: authOrgId, customBaseUrl, proxyKey, source: "auth_json", hasEnvKey, hasAuthFile, hasConfigFile, disableFreeModels };
    }
    return { apiKey: undefined, customBaseUrl, proxyKey, source: "public", hasEnvKey, hasAuthFile, hasConfigFile, disableFreeModels };
  }

  let cachedOpenCodeBinaryPath: { path: string | null; checkedAt: number } | null = null;
  async function resolveOpenCodeBinaryPath(): Promise<string | null> {
    if (cachedOpenCodeBinaryPath) {
      if (cachedOpenCodeBinaryPath.path) {
        if (cachedOpenCodeBinaryPath.path === "opencode" || fs.existsSync(cachedOpenCodeBinaryPath.path)) {
          return cachedOpenCodeBinaryPath.path;
        }
      } else if (Date.now() - cachedOpenCodeBinaryPath.checkedAt < 30_000) {
        return null;
      }
    }
    const home = os.homedir();
    const cwd = process.cwd();
    const compressedOpenCode = path.join(cwd, "node_modules", "opencode-ai", "bin", "opencode.exe.gz");
    const extractedOpenCode = path.join(os.tmpdir(), "midad-opencode-bin", "opencode");
    if (!fs.existsSync(extractedOpenCode) && fs.existsSync(compressedOpenCode)) {
      try {
        fs.mkdirSync(path.dirname(extractedOpenCode), { recursive: true });
        const tmpTarget = `${extractedOpenCode}.tmp`;
        await pipeline(
          fs.createReadStream(compressedOpenCode),
          zlib.createGunzip(),
          fs.createWriteStream(tmpTarget)
        );
        fs.chmodSync(tmpTarget, 0o755);
        fs.renameSync(tmpTarget, extractedOpenCode);
      } catch {
        // Fallback cleanly to embedded runtime
      }
    }
    const candidates = Array.from(
      new Set(
        [
          extractedOpenCode,
          path.join(cwd, "node_modules", ".bin", process.platform === "win32" ? "opencode.cmd" : "opencode"),
          path.join(cwd, "node_modules", "opencode-ai", "bin", process.platform === "win32" ? "opencode.exe" : "opencode"),
          path.join(cwd, "node_modules", "opencode-ai", "bin", "opencode.exe"),
          path.join(cwd, "node_modules", "opencode-linux-arm64", "bin", "opencode"),
          path.join(cwd, "node_modules", "opencode-linux-arm64-musl", "bin", "opencode"),
          path.join(cwd, "node_modules", "opencode-linux-x64", "bin", "opencode"),
          path.join(cwd, "node_modules", "opencode-linux-x64-baseline", "bin", "opencode"),
          path.join(cwd, "node_modules", "opencode-linux-x64-musl", "bin", "opencode"),
          path.join(cwd, "node_modules", "opencode-darwin-arm64", "bin", "opencode"),
          path.join(cwd, "node_modules", "opencode-darwin-x64", "bin", "opencode"),
          path.join(cwd, "node_modules", "opencode-windows-x64", "bin", "opencode.exe"),
          "opencode",
          path.join(home, ".opencode", "bin", "opencode"),
          path.join(home, ".local", "bin", "opencode"),
          path.join(home, ".bun", "bin", "opencode"),
          path.join(home, ".cargo", "bin", "opencode"),
          path.join(home, ".npm-global", "bin", "opencode"),
          ...(process.env.PREFIX ? [path.join(process.env.PREFIX, "bin", "opencode")] : []),
          "/usr/local/bin/opencode",
          "/usr/bin/opencode",
          "/opt/homebrew/bin/opencode",
          "/data/data/com.termux/files/usr/bin/opencode",
          "/data/data/com.termux/files/home/.opencode/bin/opencode",
          "/data/data/com.termux/files/home/.local/bin/opencode",
        ].filter(Boolean)
      )
    );
    for (const candidate of candidates) {
      try {
        if (candidate !== "opencode" && !fs.existsSync(candidate)) continue;
        await execFileAsync(candidate, ["--version"], { timeout: 3000, shell: process.platform === "win32" });
        cachedOpenCodeBinaryPath = { path: candidate, checkedAt: Date.now() };
        return candidate;
      } catch {
        // Try next candidate
      }
    }
    cachedOpenCodeBinaryPath = { path: null, checkedAt: Date.now() };
    return null;
  }

  async function hasOpenCodeCliBinary(): Promise<boolean> {
    return (await resolveOpenCodeBinaryPath()) !== null;
  }

  const devProdSync = createDevToProdSyncManager({
    cwd: process.cwd(),
    debounceMs: 450,
  });

  const openCodeRuntime = createOpenCodeRuntimeManager({
    appPort: PORT,
    resolveOpenCodeRuntimeCredentialAsync,
    refreshOpenCodeCatalog,
    resolveOpenCodeBinaryPath,
    buildOpenCodeHeaders,
    computeOpenCodeRenewWindow,
    formatOpenCodeRemainingArabic,
    performWebSearch,
    extractThinkingAndContent,
    getEnvKey,
    onQuotaStateUpdate: (st) => {
      lastOpenCodeQuotaState = st;
    },
    onSourceChanged: (relPath) => {
      devProdSync.schedule(relPath);
    },
  });
  openCodeRuntime.registerRoutes(app);
  activeOpenCodeRuntime = openCodeRuntime;

  // Permanent Dev <-> Prod Synchronization Status & Instant Trigger Endpoints
  app.get("/api/system/sync-status", (_req, res) => {
    res.json(devProdSync.getStatus());
  });

  app.post("/api/system/sync-now", async (req, res) => {
    const reason = String(req.body?.reason || "manual").trim() || "manual";
    const status = await devProdSync.triggerNow(reason);
    res.status(status.status === "error" ? 500 : 200).json(status);
  });

  app.post("/api/system/clear-cache", (_req, res) => {
    try {
      sharedModelsCatalogCache = null;
      sharedOpenRouterModelsCache = null;
      res.json({ ok: true, message: "تم تصفير كاش النماذج وبيانات الخادم بنجاح." });
    } catch (e: any) {
      res.status(500).json({ error: e?.message || "فشل تصفير الكاش" });
    }
  });

  // Safe OpenCode runtime credential presence check (returns ONLY booleans & non-secret display metadata)
  app.get("/api/opencode/status", async (req, res) => {
    const cred = await resolveOpenCodeRuntimeCredentialAsync();
    const hasCli = await hasOpenCodeCliBinary();
    const publicFreeEnabled = !cred.disableFreeModels;
    res.json({
      hasRuntimeAuth: Boolean(cred.apiKey || cred.hasAuthFile || hasCli || publicFreeEnabled),
      hasExplicitKey: Boolean(cred.apiKey),
      hasManualApiKey: Boolean(cred.isManualApiKey),
      hasCustomBaseUrl: Boolean(cred.customBaseUrl),
      authSource: cred.apiKey ? (cred.isManualApiKey ? "api_key" : cred.isOAuth ? "oauth" : cred.source) : hasCli ? "cli" : publicFreeEnabled ? "public" : "disabled",
      hasEnvKey: cred.hasEnvKey,
      hasAuthFile: cred.hasAuthFile,
      hasConfigFile: cred.hasConfigFile,
      hasCli,
      keylessFreeEnabled: publicFreeEnabled,
      oauthConnected: Boolean(cred.isOAuth && cred.apiKey),
      oauthEmail: cred.oauthEmail || null,
      oauthOrgName: cred.oauthOrgName || null,
      oauthOrgId: cred.oauthOrgId || null,
      oauthExpiresAt: cred.oauthExpiresAt || null,
      quotaState: lastOpenCodeQuotaState,
      serverUrl: openCodeRuntime.getBaseServerUrl(req),
      sessionUrl: openCodeRuntime.getSessionUrl(undefined, req),
    });
  });

  // Save user-provided OpenCode API key strictly on server (memory + auth.json 0o600, never returned to browser)
  app.post("/api/opencode/apikey", (req, res) => {
    const rawKey = typeof req.body?.apiKey === "string" ? req.body.apiKey.trim() : "";
    const cleanKey = getEnvKey(rawKey);
    if (!cleanKey || cleanKey.length < 8 || cleanKey.length > 512 || /[\s\r\n\0]/.test(cleanKey)) {
      return res.status(400).json({ error: "يرجى إدخال مفتاح OpenCode API Key صالح (بدون مسافات)." });
    }
    if (["public", "anonymous", "anon"].includes(cleanKey.toLowerCase())) {
      return res.status(400).json({ error: "الكلمة public هي للوضع المجاني التلقائي وليست مفتاح API مخصصاً." });
    }
    writeOpenCodeApiKeyRecord(cleanKey);
    lastOpenCodeQuotaState = null;
    return res.status(200).json({ ok: true, hasManualApiKey: true });
  });

  app.post("/api/opencode/apikey/clear", (_req, res) => {
    clearOpenCodeApiKeyRecord();
    lastOpenCodeQuotaState = null;
    return res.status(200).json({ ok: true, hasManualApiKey: false });
  });

  app.delete("/api/opencode/apikey", (_req, res) => {
    clearOpenCodeApiKeyRecord();
    lastOpenCodeQuotaState = null;
    return res.status(200).json({ ok: true, hasManualApiKey: false });
  });

  // Live OpenCode inference verification (checks whether current login actually responds and computes exact renewal time)
  app.post("/api/opencode/verify", async (req, res) => {
    try {
      const requestedModel =
        typeof req.body?.model === "string" && req.body.model.trim()
          ? req.body.model.trim().replace(/^opencode\//i, "")
          : "big-pickle";
      const modelId = /^[a-zA-Z0-9._:/-]{1,120}$/.test(requestedModel) ? requestedModel : "big-pickle";

      const cred = await resolveOpenCodeRuntimeCredentialAsync();
      if (!cred.apiKey && cred.disableFreeModels) {
        const renew = computeOpenCodeRenewWindow();
        const state: OpenCodeQuotaState = {
          responding: false,
          status: "auth_error",
          model: modelId,
          authSource: "disabled",
          checkedAt: Date.now(),
          httpStatus: 401,
          errorType: "FreeModelsDisabled",
          message: "النماذج المجانية معطّلة ولا يوجد مفتاح مدفوع.",
          renewsAt: renew.renewsAt,
          renewsAtIso: renew.renewsAtIso,
        };
        lastOpenCodeQuotaState = state;
        return res.json(state);
      }

      const { map } = await refreshOpenCodeCatalog(false);
      const baseMeta: OpenCodeModelMeta = map.get(modelId) || {
        id: modelId,
        recommendedApi: "chat-completions",
        baseUrl: "https://opencode.ai/inference/openai/v1",
        isFree: modelId === "big-pickle" || modelId.endsWith("-free"),
      };
      const useCustomTunnel = Boolean(!cred.isOAuth && !cred.isManualApiKey && cred.customBaseUrl);
      const modelMeta: OpenCodeModelMeta =
        useCustomTunnel && cred.customBaseUrl ? { ...baseMeta, baseUrl: cred.customBaseUrl, goBaseUrl: undefined } : baseMeta;

      const authToken = useCustomTunnel && cred.proxyKey ? cred.proxyKey : cred.apiKey || "public";
      let effectiveAuthSource = cred.isManualApiKey ? "api_key" : cred.isOAuth ? "oauth" : cred.apiKey ? cred.source : "public";
      let headers = buildOpenCodeHeaders(authToken, cred.orgId);

      // When user has not set a manual API key or OAuth, prefer the active concurrent `opencode serve` first
      if (!cred.isManualApiKey && !cred.isOAuth) {
        const srvStatus = await openCodeRuntime.getServerStatus();
        const activeServeUrl = srvStatus?.externalServerUrl;
        if (activeServeUrl && (srvStatus.mode === "managed-opencode-serve" || srvStatus.mode === "external-opencode-serve")) {
          try {
            const prefix = srvStatus.apiVersion === "v2" ? "/api" : "";
            const sRes = await fetch(`${activeServeUrl}${prefix}/session`, {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ title: `verify-${modelId}` }),
              signal: AbortSignal.timeout(4000),
            });
            if (sRes.ok) {
              const sJson: any = await sRes.json().catch(() => null);
              const sid = sJson?.id ? String(sJson.id) : "";
              if (sid) {
                const msgUrl =
                  srvStatus.apiVersion === "v2"
                    ? `${activeServeUrl}/api/session/${encodeURIComponent(sid)}/prompt`
                    : `${activeServeUrl}/session/${encodeURIComponent(sid)}/message`;
                const msgBody =
                  srvStatus.apiVersion === "v2"
                    ? { agent: "build", model: `opencode/${modelId}`, parts: [{ type: "text", text: "Reply OK" }] }
                    : { agent: "build", model: { providerID: "opencode", modelID: modelId }, parts: [{ type: "text", text: "Reply OK" }] };
                const mRes = await fetch(msgUrl, {
                  method: "POST",
                  headers: { "Content-Type": "application/json" },
                  body: JSON.stringify(msgBody),
                  signal: AbortSignal.timeout(15000),
                });
                await fetch(`${activeServeUrl}${prefix}/session/${encodeURIComponent(sid)}`, { method: "DELETE" }).catch(() => {});
                if (mRes.ok) {
                  const mJson: any = await mRes.json().catch(() => null);
                  const parts: any[] = Array.isArray(mJson?.parts) ? mJson.parts : [];
                  const txt = parts.filter((p) => p?.type === "text" && typeof p.text === "string").map((p) => p.text).join("").trim();
                  if (txt && !mJson?.info?.error) {
                    const serveRenew = computeOpenCodeRenewWindow();
                    const state: OpenCodeQuotaState = {
                      responding: true,
                      status: "active",
                      model: modelId,
                      authSource: "public",
                      checkedAt: Date.now(),
                      httpStatus: 200,
                      message: "النموذج متصل ويرد فعلياً عبر خادم OpenCode المتزامن (الوضع العام بدون مفتاح).",
                      replyPreview: txt.slice(0, 80) || "OK",
                      retryAfterSec: null,
                      renewsAt: serveRenew.renewsAt,
                      renewsAtIso: serveRenew.renewsAtIso,
                    };
                    lastOpenCodeQuotaState = state;
                    return res.json(state);
                  }
                }
              }
            }
          } catch {
            // Fall through to HTTP/CLI verification
          }
        }
      }

      let probeResult = await callOpenCodeUpstream(
        modelMeta,
        headers,
        [{ role: "user", content: "أجب بكلمة واحدة فقط: متصل" }],
        { max_tokens: 12, temperature: 0, timeoutMs: useCustomTunnel ? 15000 : 25000 }
      );

      // If a stale custom tunnel (OPENCODE_BASE_URL) fails with network/HTML error, fall back to direct official endpoint
      if (
        !probeResult.ok &&
        useCustomTunnel &&
        (probeResult.status === 502 ||
          probeResult.status === 504 ||
          probeResult.status === 530 ||
          probeResult.data?.error?.type === "NetworkError" ||
          probeResult.data?.error?.type === "TimeoutError" ||
          probeResult.data?.error?.type === "UpstreamHtmlError")
      ) {
        const directToken = cred.apiKey || "public";
        effectiveAuthSource = cred.isOAuth ? "oauth" : cred.apiKey ? cred.source : "public";
        headers = buildOpenCodeHeaders(directToken, cred.orgId);
        probeResult = await callOpenCodeUpstream(
          baseMeta,
          headers,
          [{ role: "user", content: "أجب بكلمة واحدة فقط: متصل" }],
          { max_tokens: 12, temperature: 0, timeoutMs: 25000 }
        );
      }

      const authSource = effectiveAuthSource;
      // If direct HTTP failed (e.g. 429 from cloud IP) and bundled opencode CLI exists (without manual key/OAuth override), verify via bundled CLI!
      if (!probeResult.ok && !cred.isManualApiKey && !cred.isOAuth) {
        const cliBin = await resolveOpenCodeBinaryPath();
        if (cliBin) {
          try {
            const cliEnv: NodeJS.ProcessEnv = { ...process.env, NO_COLOR: "1", FORCE_COLOR: "0" };
            for (const k of ["OPENCODE_API_KEY", "OPENCODE_ZEN_API_KEY", "OPENCODE_TOKEN", "OPENCODE_KEY", "ZEN_API_KEY", "OPENCODE_BASE_URL", "OPENCODE_UPSTREAM_URL", "OPENCODE_PROXY_KEY"]) {
              delete cliEnv[k];
            }
            const cliOut = await execFileAsync(
              cliBin,
              ["run", "--format", "json", "--model", `opencode/${modelId}`, "Reply OK"],
              { timeout: 15000, maxBuffer: 2 * 1024 * 1024, shell: process.platform === "win32", env: cliEnv }
            );
            const txtChunks: string[] = [];
            for (const ln of String(cliOut.stdout || "").split("\n")) {
              if (!ln.trim().startsWith("{")) continue;
              try {
                const ev = JSON.parse(ln);
                const part = ev?.part || ev?.data?.part || ev;
                if (part?.type === "text" && typeof part?.text === "string") txtChunks.push(part.text);
              } catch { /* ignore */ }
            }
            const cliReply = txtChunks.join("").trim();
            if (cliReply) {
              const cliRenew = computeOpenCodeRenewWindow();
              const state: OpenCodeQuotaState = {
                responding: true,
                status: "active",
                model: modelId,
                authSource: "cli",
                checkedAt: Date.now(),
                httpStatus: 200,
                message: "النموذج متصل ويرد فعلياً عبر OpenCode CLI المحلي (الوضع العام بدون مفتاح).",
                replyPreview: cliReply.slice(0, 80) || "OK",
                retryAfterSec: null,
                renewsAt: cliRenew.renewsAt,
                renewsAtIso: cliRenew.renewsAtIso,
              };
              lastOpenCodeQuotaState = state;
              return res.json(state);
            }
          } catch {
            // proceed to existing error handling
          }
        }
      }

      // If a manual API key hit 429 FreeUsageLimitError on big-pickle, check whether the key has Go/Zen credits on a Go/Zen model
      if (
        !probeResult.ok &&
        cred.isManualApiKey &&
        (probeResult.status === 429 || probeResult.data?.error?.type === "FreeUsageLimitError")
      ) {
        const paidCheckMeta: OpenCodeModelMeta = map.get("glm-5.3") || {
          id: "glm-5.3",
          recommendedApi: "chat-completions",
          baseUrl: "https://opencode.ai/inference/openai/v1",
          goBaseUrl: "https://opencode.ai/inference/go/openai/v1",
          isFree: false,
        };
        const [zenPaid, goPaid] = await Promise.all([
          callOpenCodeUpstream(paidCheckMeta, headers, [{ role: "user", content: "OK" }], { max_tokens: 6, temperature: 0, timeoutMs: 8000 }),
          paidCheckMeta.goBaseUrl
            ? callOpenCodeUpstream({ ...paidCheckMeta, baseUrl: paidCheckMeta.goBaseUrl }, headers, [{ role: "user", content: "OK" }], { max_tokens: 6, temperature: 0, timeoutMs: 8000 })
            : Promise.resolve({ ok: false, status: 404, data: null }),
        ]);
        const workingPaid = goPaid.ok ? goPaid : zenPaid.ok ? zenPaid : null;
        if (workingPaid) {
          const paidRenew = computeOpenCodeRenewWindow();
          const paidReply = String(workingPaid.data?.choices?.[0]?.message?.content || "").trim();
          const state: OpenCodeQuotaState = {
            responding: true,
            status: "active",
            model: "glm-5.3",
            authSource,
            checkedAt: Date.now(),
            httpStatus: 200,
            message: "مفتاح OpenCode يعمل ويرد فعلياً (عبر رصيد Zen أو اشتراك Go؛ اختر نموذجاً مدفوعاً/Go مثل glm-5.3).",
            replyPreview: paidReply.slice(0, 80) || "OK",
            retryAfterSec: null,
            renewsAt: paidRenew.renewsAt,
            renewsAtIso: paidRenew.renewsAtIso,
          };
          lastOpenCodeQuotaState = state;
          return res.json(state);
        }
      }

      const renew = computeOpenCodeRenewWindow(probeResult.serverDateMs, probeResult.retryAfterSec);

      if (probeResult.ok) {
        const rawReply = String(probeResult.data?.choices?.[0]?.message?.content || "").trim();
        const state: OpenCodeQuotaState = {
          responding: true,
          status: "active",
          model: modelId,
          authSource,
          checkedAt: Date.now(),
          httpStatus: probeResult.status || 200,
          message: cred.isManualApiKey
            ? "مفتاح OpenCode API Key يعمل ويرد فعلياً الآن."
            : "النموذج متصل ويرد فعلياً بالجلسة الحالية.",
          replyPreview: rawReply.slice(0, 80) || "OK",
          retryAfterSec: null,
          renewsAt: renew.renewsAt,
          renewsAtIso: renew.renewsAtIso,
        };
        lastOpenCodeQuotaState = state;
        return res.json(state);
      }

      const errType = String(probeResult.data?.error?.type || "");
      const rawMsg = String(probeResult.data?.error?.message || probeResult.data?.message || "").trim();
      const statusKind: OpenCodeQuotaState["status"] =
        errType === "FreeUsageLimitError" || probeResult.status === 429
          ? "quota_exhausted"
          : probeResult.status === 402
            ? "insufficient_balance"
            : errType === "AuthError" || probeResult.status === 401
              ? "auth_error"
              : "error";

      const remText = formatOpenCodeRemainingArabic(renew.remainingSec);
      const message =
        statusKind === "quota_exhausted"
          ? cred.isManualApiKey
            ? `مفتاح API صالح ومقبول لدى OpenCode (بدون رصيد Zen مدفوع أو اشتراك Go)، لكن خادم opencode.ai رفض الطلب المجاني من هذا الخادم السحابي بـ FreeUsageLimitError${remText ? ` (${remText})` : ""}. قد يعمل نفس المفتاح من جهازك المحلي، أما من الخادم السحابي فيتطلب رصيد Zen / اشتراك Go أو انتظار التصفير.`
            : `الحساب مصادَق، لكن خادم OpenCode أعاد حد الحصة المجانية${remText ? ` (${remText})` : ""}: ${rawMsg}`
          : statusKind === "insufficient_balance"
            ? `النموذج (${modelId}) يتطلب رصيد Zen أو اشتراك OpenCode Go.`
            : statusKind === "auth_error"
              ? cred.isManualApiKey
                ? `مفتاح OpenCode المدخل غير صالح أو مرفوض (${rawMsg || probeResult.status}).`
                : `انتهت الجلسة أو تعذر التوثيق (${rawMsg || probeResult.status}).`
              : rawMsg || `تعذر التحقق (${probeResult.status}).`;

      const state: OpenCodeQuotaState = {
        responding: false,
        status: statusKind,
        model: modelId,
        authSource,
        checkedAt: Date.now(),
        httpStatus: probeResult.status || 502,
        errorType: errType || null,
        message,
        replyPreview: null,
        retryAfterSec: probeResult.retryAfterSec ?? renew.remainingSec,
        renewsAt: renew.renewsAt,
        renewsAtIso: renew.renewsAtIso,
      };
      lastOpenCodeQuotaState = state;
      return res.json(state);
    } catch (err: any) {
      const renew = computeOpenCodeRenewWindow();
      const state: OpenCodeQuotaState = {
        responding: false,
        status: "error",
        model: "big-pickle",
        authSource: "unknown",
        checkedAt: Date.now(),
        httpStatus: 500,
        errorType: "VerifyError",
        message: err?.message || "تعذر فحص حالة OpenCode.",
        renewsAt: renew.renewsAt,
        renewsAtIso: renew.renewsAtIso,
      };
      lastOpenCodeQuotaState = state;
      return res.json(state);
    }
  });

  // Start OpenCode Console OAuth Device Code flow (keyless sign-in)
  app.post("/api/opencode/oauth/start", async (_req, res) => {
    try {
      const now = Date.now();
      for (const [id, flow] of pendingOpenCodeOAuthFlows.entries()) {
        if (flow.expiresAt <= now) pendingOpenCodeOAuthFlows.delete(id);
      }
      if (pendingOpenCodeOAuthFlows.size > 50) {
        const oldestKey = pendingOpenCodeOAuthFlows.keys().next().value;
        if (oldestKey) pendingOpenCodeOAuthFlows.delete(oldestKey);
      }

      const server = OPENCODE_CONSOLE_SERVER;
      const upstream = await fetch(`${server}/auth/device/code`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "application/json",
          "User-Agent": OPENCODE_USER_AGENT,
        },
        body: JSON.stringify({
          client_id: OPENCODE_OAUTH_CLIENT_ID,
          supports_org_scope: true,
        }),
        signal: AbortSignal.timeout(15000),
      });

      const rawText = await upstream.text();
      let device: any = null;
      try {
        device = JSON.parse(rawText);
      } catch {
        device = null;
      }

      if (!upstream.ok || !device?.device_code || !device?.user_code || !device?.verification_uri_complete) {
        return res.status(upstream.status || 502).json({
          error: device?.error_description || device?.error || "تعذر بدء تسجيل الدخول عبر OpenCode Console.",
        });
      }

      const completeUrl = new URL(String(device.verification_uri_complete), `${server}/`);
      if (completeUrl.protocol !== "https:" && completeUrl.protocol !== "http:") {
        return res.status(502).json({ error: "رابط التحقق المستلم من OpenCode غير صالح." });
      }
      const baseUri = new URL(String(device.verification_uri || "/console/device"), `${server}/`);
      if (baseUri.protocol !== "https:" && baseUri.protocol !== "http:") {
        return res.status(502).json({ error: "عنوان التحقق المستلم من OpenCode غير صالح." });
      }

      const flowId = crypto.randomUUID();
      const intervalSec = Math.max(3, Math.min(30, Number(device.interval) || 5));
      const expiresInSec = Math.max(60, Number(device.expires_in) || 600);

      pendingOpenCodeOAuthFlows.set(flowId, {
        deviceCode: String(device.device_code),
        userCode: String(device.user_code),
        verificationUri: baseUri.href,
        verificationUriComplete: completeUrl.href,
        server,
        intervalSec,
        expiresAt: now + expiresInSec * 1000,
      });

      return res.status(200).json({
        flowId,
        userCode: String(device.user_code),
        verificationUri: baseUri.href,
        verificationUriComplete: completeUrl.href,
        interval: intervalSec,
        expiresIn: expiresInSec,
      });
    } catch (err: any) {
      const isTimeout = err?.name === "TimeoutError" || err?.name === "AbortError";
      return res.status(isTimeout ? 504 : 502).json({
        error: isTimeout
          ? "انتهت مهلة الاتصال بخادم OpenCode للمصادقة."
          : `تعذر بدء المصادقة: ${err?.message || "Network error"}`,
      });
    }
  });

  // Poll OpenCode Console OAuth Device Code completion
  app.post("/api/opencode/oauth/poll", async (req, res) => {
    const flowId = typeof req.body?.flowId === "string" ? req.body.flowId.trim() : "";
    if (!flowId) {
      return res.status(400).json({ status: "failed", error: "معرّف الجلسة (flowId) مطلوب." });
    }

    const flow = pendingOpenCodeOAuthFlows.get(flowId);
    if (!flow || flow.expiresAt <= Date.now()) {
      pendingOpenCodeOAuthFlows.delete(flowId);
      return res.status(410).json({
        status: "expired",
        error: "انتهت صلاحية رمز التسجيل؛ يرجى الضغط على تسجيل الدخول مرة أخرى.",
      });
    }

    try {
      const tokenRes = await fetch(`${flow.server}/auth/device/token`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "application/json",
          "User-Agent": OPENCODE_USER_AGENT,
        },
        body: JSON.stringify({
          grant_type: "urn:ietf:params:oauth:grant-type:device_code",
          device_code: flow.deviceCode,
          client_id: OPENCODE_OAUTH_CLIENT_ID,
        }),
        signal: AbortSignal.timeout(15000),
      });

      const rawText = await tokenRes.text();
      let result: any = null;
      try {
        result = JSON.parse(rawText);
      } catch {
        result = null;
      }

      if (result?.access_token) {
        let user: { id?: string; email?: string } | null = null;
        let orgs: Array<{ id: string; name: string }> = [];

        try {
          const authHeaders = {
            Authorization: `Bearer ${result.access_token}`,
            Accept: "application/json",
            "User-Agent": OPENCODE_USER_AGENT,
          };
          const [userRes, orgsRes] = await Promise.allSettled([
            fetch(`${flow.server}/api/user`, { headers: authHeaders, signal: AbortSignal.timeout(10000) }),
            fetch(`${flow.server}/api/orgs`, { headers: authHeaders, signal: AbortSignal.timeout(10000) }),
          ]);
          if (userRes.status === "fulfilled" && userRes.value.ok) {
            user = await userRes.value.json().catch(() => null);
          }
          if (orgsRes.status === "fulfilled" && orgsRes.value.ok) {
            const parsedOrgs = await orgsRes.value.json().catch(() => []);
            if (Array.isArray(parsedOrgs)) orgs = parsedOrgs;
          }
        } catch {
          // Proceed even if optional profile enrichment fails
        }

        const requestedOrgId = typeof result.org_id === "string" && result.org_id ? result.org_id : null;
        const selectedOrg =
          requestedOrgId == null
            ? [...orgs].sort((a, b) => String(a.name || "").localeCompare(String(b.name || "")) || String(a.id || "").localeCompare(String(b.id || "")))[0]
            : orgs.find((o) => o.id === requestedOrgId);

        const record: OpenCodeOAuthRecord = {
          type: "oauth",
          methodID: OPENCODE_OAUTH_METHOD_ID,
          access: String(result.access_token),
          refresh: typeof result.refresh_token === "string" ? result.refresh_token : "",
          expires: Date.now() + (Number(result.expires_in) || 3600) * 1000,
          metadata: {
            server: flow.server,
            accountID: user?.id,
            email: user?.email,
            orgID: selectedOrg?.id || requestedOrgId || undefined,
            orgName: selectedOrg?.name,
          },
        };

        openCodeManualApiKey = null;
        openCodeManualApiKeyClearedExplicitly = true;
        writeOpenCodeOAuthRecord(record);
        lastOpenCodeQuotaState = null;
        pendingOpenCodeOAuthFlows.delete(flowId);

        return res.status(200).json({
          status: "connected",
          email: record.metadata?.email || null,
          orgName: record.metadata?.orgName || null,
          orgId: record.metadata?.orgID || null,
        });
      }

      if (result?.error === "authorization_pending") {
        return res.status(200).json({ status: "pending", interval: flow.intervalSec });
      }

      if (result?.error === "slow_down") {
        flow.intervalSec = Math.min(flow.intervalSec + 5, 30);
        return res.status(200).json({ status: "pending", slowDown: true, interval: flow.intervalSec });
      }

      if (result?.error === "expired_token" || result?.error === "access_denied") {
        pendingOpenCodeOAuthFlows.delete(flowId);
        return res.status(200).json({
          status: result.error === "expired_token" ? "expired" : "denied",
          error:
            result.error === "access_denied"
              ? "تم إلغاء أو رفض طلب تسجيل الدخول."
              : "انتهت صلاحية رمز التسجيل؛ يرجى المحاولة مجدداً.",
        });
      }

      return res.status(tokenRes.status || 400).json({
        status: "failed",
        error: result?.error_description || result?.error || "تعذر إتمام المصادقة مع OpenCode.",
      });
    } catch (err: any) {
      const isTimeout = err?.name === "TimeoutError" || err?.name === "AbortError";
      return res.status(200).json({
        status: "pending",
        interval: flow.intervalSec,
        transientError: isTimeout ? "timeout" : "network",
      });
    }
  });

  // Disconnect / sign out of OpenCode OAuth session
  app.post("/api/opencode/oauth/logout", (_req, res) => {
    clearOpenCodeOAuthRecord();
    lastOpenCodeQuotaState = null;
    pendingOpenCodeOAuthFlows.clear();
    res.json({ ok: true });
  });


  // Helper to invoke OpenAI-compatible / Pollinations / HuggingFace chat endpoint cleanly
  async function callOpenAICompatible(
    fullURL: string,
    headers: Record<string, string>,
    payload: any,
    timeoutMs = 0
  ): Promise<{ ok: boolean; status: number; data: any; retryAfterSec?: number; serverDateMs?: number }> {
    let response: Response;
    try {
      response = await fetch(fullURL, {
        method: "POST",
        headers,
        body: JSON.stringify(payload),
        ...(timeoutMs > 0 ? { signal: AbortSignal.timeout(timeoutMs) } : {}),
      });
    } catch (err: any) {
      const isTimeout = err?.name === "TimeoutError" || err?.name === "AbortError";
      return {
        ok: false,
        status: isTimeout ? 504 : 502,
        data: {
          error: {
            type: isTimeout ? "TimeoutError" : "NetworkError",
            message: isTimeout
              ? "انتهت مهلة انتظار الاستجابة من المزود البعيد؛ تحقق من سرعة الاتصال أو حاول بنموذج أسرع."
              : `تعذر الاتصال بالخادم البعيد: ${err?.message || "Network error"}`,
          },
        },
      };
    }

    const rawRetryAfter = Number(response.headers.get("retry-after"));
    const retryAfterSec = Number.isFinite(rawRetryAfter) && rawRetryAfter > 0 ? Math.round(rawRetryAfter) : undefined;
    const rawDate = response.headers.get("date");
    const parsedDate = rawDate ? Date.parse(rawDate) : NaN;
    const serverDateMs = Number.isFinite(parsedDate) ? parsedDate : undefined;
    const responseText = await response.text();
    const trimmedText = responseText.trim();
    const contentType = (response.headers.get("content-type") || "").toLowerCase();
    const looksLikeHtml = contentType.includes("text/html") || /^<(?:!doctype|html|head|body)\b/i.test(trimmedText);
    if (looksLikeHtml) {
      return {
        ok: false,
        status: response.status >= 400 ? response.status : 502,
        retryAfterSec,
        serverDateMs,
        data: {
          error: {
            type: "UpstreamHtmlError",
            message: `أرجع الخادم البعيد صفحة ويب (HTML ${response.status}) بدلاً من استجابة JSON صالحة.`,
          },
        },
      };
    }
    let data: any;
    try {
      data = JSON.parse(responseText);
    } catch {
      if (response.ok && trimmedText) {
        // Plain-text fallback (occasionally returned by non-HTML free endpoints)
        data = {
          model: payload.model,
          choices: [{ message: { role: "assistant", content: trimmedText } }],
        };
      } else {
        return {
          ok: false,
          status: response.status || 502,
          retryAfterSec,
          serverDateMs,
          data: {
            error: { message: `استجابة غير صالحة من المزود (Invalid JSON). الحالة: ${response.status}` },
            rawResponse: responseText.substring(0, 500),
          },
        };
      }
    }

    return { ok: response.ok && !data?.error, status: response.status, data, retryAfterSec, serverDateMs };
  }

  async function callOpenCodeUpstream(
    meta: OpenCodeModelMeta,
    headers: Record<string, string>,
    messages: Array<{ role: string; content: string }>,
    opts: { temperature?: number; max_tokens?: number; response_format?: any; timeoutMs?: number }
  ): Promise<{ ok: boolean; status: number; data: any; retryAfterSec?: number; serverDateMs?: number }> {
    const reqTimeoutMs = opts.timeoutMs && opts.timeoutMs > 0 ? opts.timeoutMs : 0;
    if (meta.recommendedApi === "messages") {
      const systemText = messages
        .filter((m) => m.role === "system")
        .map((m) => m.content)
        .join("\n\n");
      const anthropicMsgs = messages
        .filter((m) => m.role !== "system")
        .map((m) => ({
          role: m.role === "assistant" ? "assistant" : "user",
          content: m.content,
        }));
      const anthHeaders: Record<string, string> = {
        ...headers,
        "anthropic-version": "2023-06-01",
      };
      if (headers.Authorization?.startsWith("Bearer ")) {
        anthHeaders["x-api-key"] = headers.Authorization.slice(7);
      }
      const payload: any = {
        model: meta.id,
        messages: anthropicMsgs.length > 0 ? anthropicMsgs : [{ role: "user", content: "مرحباً" }],
        max_tokens: opts.max_tokens && opts.max_tokens > 0 ? opts.max_tokens : 65536,
      };
      if (systemText) payload.system = systemText;
      if (typeof opts.temperature === "number") payload.temperature = opts.temperature;

      let resp: Response;
      try {
        resp = await fetch(`${meta.baseUrl}/messages`, {
          method: "POST",
          headers: anthHeaders,
          body: JSON.stringify(payload),
          ...(reqTimeoutMs > 0 ? { signal: AbortSignal.timeout(reqTimeoutMs) } : {}),
        });
      } catch (err: any) {
        const isTimeout = err?.name === "TimeoutError" || err?.name === "AbortError";
        return {
          ok: false,
          status: isTimeout ? 504 : 502,
          data: {
            error: {
              type: isTimeout ? "TimeoutError" : "NetworkError",
              message: isTimeout
                ? "انتهت مهلة انتظار استجابة OpenCode عبر النفق أو الخادم البعيد."
                : `تعذر الاتصال بخادم OpenCode: ${err?.message || "Network error"}`,
            },
          },
        };
      }
      const rawRetryAfter = Number(resp.headers.get("retry-after"));
      const retryAfterSec = Number.isFinite(rawRetryAfter) && rawRetryAfter > 0 ? Math.round(rawRetryAfter) : undefined;
      const rawDate = resp.headers.get("date");
      const parsedDate = rawDate ? Date.parse(rawDate) : NaN;
      const serverDateMs = Number.isFinite(parsedDate) ? parsedDate : undefined;
      const rawText = await resp.text();
      const looksLikeHtml =
        (resp.headers.get("content-type") || "").toLowerCase().includes("text/html") ||
        /^<(?:!doctype|html|head|body)\b/i.test(rawText.trim());
      if (looksLikeHtml) {
        return {
          ok: false,
          status: resp.status >= 400 ? resp.status : 502,
          retryAfterSec,
          serverDateMs,
          data: {
            error: {
              type: "UpstreamHtmlError",
              message: `أرجع خادم OpenCode صفحة ويب (HTML ${resp.status}) بدلاً من استجابة JSON صالحة.`,
            },
          },
        };
      }
      let json: any;
      try {
        json = JSON.parse(rawText);
      } catch {
        return { ok: false, status: resp.status || 502, retryAfterSec, serverDateMs, data: { error: { message: rawText.slice(0, 300) } } };
      }
      if (!resp.ok || json?.error || json?.type === "error") {
        return { ok: false, status: resp.status || 500, retryAfterSec, serverDateMs, data: json };
      }
      const contentBlocks = Array.isArray(json?.content) ? json.content : [];
      const thinkingText = contentBlocks
        .filter((b: any) => b?.type === "thinking")
        .map((b: any) => b.thinking || b.text || "")
        .join("\n");
      const answerText = contentBlocks
        .filter((b: any) => b?.type === "text")
        .map((b: any) => b.text || "")
        .join("");
      return {
        ok: true,
        status: resp.status,
        data: {
          model: json?.model || meta.id,
          choices: [
            {
              message: {
                role: "assistant",
                content: answerText,
                reasoning_content: thinkingText || undefined,
              },
              finish_reason: json?.stop_reason === "max_tokens" ? "length" : "stop",
            },
          ],
        },
      };
    }

    if (meta.recommendedApi === "responses") {
      const systemText = messages
        .filter((m) => m.role === "system")
        .map((m) => m.content)
        .join("\n\n");
      const inputItems = messages
        .filter((m) => m.role !== "system")
        .map((m) => ({
          role: m.role === "assistant" ? "assistant" : "user",
          content: m.content,
        }));
      const payload: any = {
        model: meta.id,
        input: inputItems.length > 0 ? inputItems : [{ role: "user", content: "مرحباً" }],
        ...(opts.max_tokens && opts.max_tokens > 0 ? { max_output_tokens: opts.max_tokens } : {}),
      };
      if (systemText) payload.instructions = systemText;
      if (typeof opts.temperature === "number") payload.temperature = opts.temperature;

      let resp: Response;
      try {
        resp = await fetch(`${meta.baseUrl}/responses`, {
          method: "POST",
          headers,
          body: JSON.stringify(payload),
          ...(reqTimeoutMs > 0 ? { signal: AbortSignal.timeout(reqTimeoutMs) } : {}),
        });
      } catch (err: any) {
        const isTimeout = err?.name === "TimeoutError" || err?.name === "AbortError";
        return {
          ok: false,
          status: isTimeout ? 504 : 502,
          data: {
            error: {
              type: isTimeout ? "TimeoutError" : "NetworkError",
              message: isTimeout
                ? "انتهت مهلة انتظار استجابة OpenCode عبر النفق أو الخادم البعيد."
                : `تعذر الاتصال بخادم OpenCode: ${err?.message || "Network error"}`,
            },
          },
        };
      }
      const rawRetryAfter = Number(resp.headers.get("retry-after"));
      const retryAfterSec = Number.isFinite(rawRetryAfter) && rawRetryAfter > 0 ? Math.round(rawRetryAfter) : undefined;
      const rawDate = resp.headers.get("date");
      const parsedDate = rawDate ? Date.parse(rawDate) : NaN;
      const serverDateMs = Number.isFinite(parsedDate) ? parsedDate : undefined;
      const rawText = await resp.text();
      const looksLikeHtml =
        (resp.headers.get("content-type") || "").toLowerCase().includes("text/html") ||
        /^<(?:!doctype|html|head|body)\b/i.test(rawText.trim());
      if (looksLikeHtml) {
        return {
          ok: false,
          status: resp.status >= 400 ? resp.status : 502,
          retryAfterSec,
          serverDateMs,
          data: {
            error: {
              type: "UpstreamHtmlError",
              message: `أرجع خادم OpenCode صفحة ويب (HTML ${resp.status}) بدلاً من استجابة JSON صالحة.`,
            },
          },
        };
      }
      let json: any;
      try {
        json = JSON.parse(rawText);
      } catch {
        return { ok: false, status: resp.status || 502, retryAfterSec, serverDateMs, data: { error: { message: rawText.slice(0, 300) } } };
      }
      if (!resp.ok || json?.error || json?.type === "error") {
        return { ok: false, status: resp.status || 500, retryAfterSec, serverDateMs, data: json };
      }
      let outText = typeof json?.output_text === "string" ? json.output_text : "";
      let reasoningText = "";
      if (!outText && Array.isArray(json?.output)) {
        for (const item of json.output) {
          if (item?.type === "reasoning" && Array.isArray(item?.summary)) {
            reasoningText += item.summary.map((s: any) => s?.text || "").join("\n");
          }
          if (item?.type === "message" && Array.isArray(item?.content)) {
            outText += item.content
              .filter((c: any) => c?.type === "output_text" || c?.type === "text")
              .map((c: any) => c?.text || "")
              .join("");
          }
        }
      }
      return {
        ok: true,
        status: resp.status,
        data: {
          model: json?.model || meta.id,
          choices: [
            {
              message: {
                role: "assistant",
                content: outText,
                reasoning_content: reasoningText || undefined,
              },
              finish_reason:
                json?.status === "incomplete" && json?.incomplete_details?.reason === "max_output_tokens"
                  ? "length"
                  : "stop",
            },
          ],
        },
      };
    }

    const payload: any = {
      model: meta.id,
      messages,
      ...(opts.max_tokens && opts.max_tokens > 0 ? { max_tokens: opts.max_tokens } : {}),
    };
    if (typeof opts.temperature === "number") payload.temperature = opts.temperature;
    if (opts.response_format) payload.response_format = opts.response_format;
    return callOpenAICompatible(`${meta.baseUrl}/chat/completions`, headers, payload, reqTimeoutMs);
  }

  // Dedicated OpenCode Runtime Route (Official keyless `Bearer public` for free models, Zero Gemini fallback, Zero UI key exposure)
  app.post("/api/proxy/opencode", async (req, res) => {
    try {
      const { model: rawModel, messages, temperature, max_tokens, response_format, enableWebSearch, enableDeepThinking, searchQuery } = req.body || {};
      const cleanModel = typeof rawModel === "string" ? rawModel.trim().replace(/^opencode\//i, "") : "big-pickle";

      if (!/^[a-zA-Z0-9._:/-]{1,120}$/.test(cleanModel)) {
        return res.status(400).json({ error: { message: "معرّف نموذج OpenCode غير صالح." } });
      }
      if (cleanModel.toLowerCase().startsWith("gemini-") || cleanModel.toLowerCase().startsWith("imagen-")) {
        return res.status(400).json({ error: { message: "مزود OpenCode مخصص لنماذج OpenCode فقط بدون نماذج Google." } });
      }
      if (!Array.isArray(messages) || messages.length === 0) {
        return res.status(400).json({ error: { message: "الرسائل مطلوبة." } });
      }

      const cred = await resolveOpenCodeRuntimeCredentialAsync();
      const { map } = await refreshOpenCodeCatalog(false);
      const baseMeta: OpenCodeModelMeta = map.get(cleanModel) || {
        id: cleanModel,
        recommendedApi: cleanModel.startsWith("claude-")
          ? "messages"
          : (cleanModel.startsWith("gpt-") || cleanModel.startsWith("grok-") || cleanModel.startsWith("muse-"))
            ? "responses"
            : "chat-completions",
        baseUrl: cleanModel.startsWith("claude-")
          ? "https://opencode.ai/inference/anthropic/v1"
          : "https://opencode.ai/inference/openai/v1",
        isFree: cleanModel === "big-pickle" || cleanModel.endsWith("-free"),
      };
      // Never route personal OAuth or manual API key tokens through an external custom tunnel URL
      const useCustomTunnel = Boolean(!cred.isOAuth && !cred.isManualApiKey && cred.customBaseUrl);
      const modelMeta: OpenCodeModelMeta = useCustomTunnel && cred.customBaseUrl
        ? { ...baseMeta, baseUrl: cred.customBaseUrl, goBaseUrl: undefined }
        : baseMeta;

      const workingMessages: Array<{ role: string; content: string }> = messages.map((m: any) => ({
        role: String(m.role || "user"),
        content: typeof m.content === "string" ? m.content : JSON.stringify(m.content),
      }));

      let webSources: WebSearchResult[] = [];
      let searchQueries: string[] = [];
      const lastUserMsg = [...workingMessages].reverse().find((m) => m.role === "user");
      const rawUserText = lastUserMsg?.content || "";

      if (enableWebSearch) {
        const queryToUse = searchQuery || rawUserText;
        const searchOutcome = await performWebSearch(queryToUse);
        if (searchOutcome.query) searchQueries.push(searchOutcome.query);
        webSources = searchOutcome.results;

        const webBlock =
          webSources.length > 0
            ? `\n\n=== نتائج بحث الويب الحية للاستعلام: "${searchOutcome.query}" ===\n` +
              webSources.map((s, idx) => `[${idx + 1}] ${s.title}\nالرابط: ${s.url}\nالملخص: ${s.snippet || "—"}`).join("\n\n") +
              `\n=== وثّق الروابط الفعلية أعلاه بصيغة Markdown ولا تخترع روابط ===\n`
            : `\n\n[ملاحظة بحث الويب: لم تُعثر نتائج إضافية لـ "${searchOutcome.query}"؛ أجب بدقة علمية دون اختلاق مصادر.]\n`;

        const sysIdx = workingMessages.findIndex((m) => m.role === "system");
        if (sysIdx !== -1) {
          workingMessages[sysIdx].content += webBlock;
        } else if (workingMessages.length > 0) {
          workingMessages[workingMessages.length - 1].content += webBlock;
        }
      }

      const stripAnsi = (s: string) => s.replace(/\u001b\[[0-9;?]*[a-zA-Z]/g, "").replace(/\r/g, "");
      let lastCliErrorMessage: string | null = null;

      // Helper to run local opencode CLI if installed on user's machine (Termux / Ubuntu / Linux / macOS)
      const tryLocalOpenCodeCli = async (): Promise<{ content: string; thinking?: string } | null> => {
        const cliBin = await resolveOpenCodeBinaryPath();
        if (!cliBin) return null;
        const rawPrompt = workingMessages
          .map((m) => `${m.role === "system" ? "[System]" : m.role === "assistant" ? "[Assistant]" : "[User]"}: ${m.content}`)
          .join("\n\n");
        const safePrompt = rawPrompt.startsWith("-") ? ` ${rawPrompt}` : rawPrompt;
        const cliEnv: NodeJS.ProcessEnv = { ...process.env, NO_COLOR: "1", FORCE_COLOR: "0" };
        // Do not let stale/public/tunnel env vars break OpenCode CLI's own OAuth/free auth
        if (!cred.hasEnvKey || cred.isOAuth) {
          delete cliEnv.OPENCODE_API_KEY;
          delete cliEnv.OPENCODE_ZEN_API_KEY;
          delete cliEnv.OPENCODE_TOKEN;
          delete cliEnv.OPENCODE_KEY;
          delete cliEnv.ZEN_API_KEY;
          delete cliEnv.OPENCODE_BASE_URL;
          delete cliEnv.OPENCODE_UPSTREAM_URL;
          delete cliEnv.OPENCODE_PROXY_KEY;
        }

        const runCli = (args: string[]) =>
          execFileAsync(cliBin, args, {
            maxBuffer: 64 * 1024 * 1024,
            shell: process.platform === "win32",
            env: cliEnv,
          });

        let stdoutStr = "";
        let stderrStr = "";
        try {
          const out = await runCli(["run", "--format", "json", "--model", `opencode/${cleanModel}`, safePrompt]);
          stdoutStr = String(out.stdout || "");
          stderrStr = String(out.stderr || "");
        } catch (err: any) {
          const errOut = stripAnsi(String(err?.stdout || "") + "\n" + String(err?.stderr || "")).trim();
          // Retry without --format json if an older CLI build rejects the flag
          if (/unknown (option|flag)|unexpected argument.*format/i.test(errOut)) {
            const fallbackOut = await runCli(["run", "--model", `opencode/${cleanModel}`, safePrompt]);
            stdoutStr = String(fallbackOut.stdout || "");
            stderrStr = String(fallbackOut.stderr || "");
          } else {
            // Check NDJSON error event inside stdout/stderr if present
            for (const line of errOut.split("\n")) {
              const t = line.trim();
              if (!t.startsWith("{")) continue;
              try {
                const ev = JSON.parse(t);
                const msg = ev?.error?.message || ev?.error?.data?.message || ev?.data?.error?.message || ev?.message;
                if (typeof msg === "string" && msg.trim()) {
                  lastCliErrorMessage = msg.trim();
                  break;
                }
              } catch {
                // ignore
              }
            }
            if (!lastCliErrorMessage && errOut) {
              lastCliErrorMessage = errOut.split("\n").filter(Boolean).slice(-3).join(" ").slice(0, 320);
            }
            throw err;
          }
        }

        const textChunks: string[] = [];
        const thinkingChunks: string[] = [];
        let parsedJsonLines = 0;

        for (const rawLine of stdoutStr.split("\n")) {
          const line = stripAnsi(rawLine).trim();
          if (!line || !line.startsWith("{")) continue;
          try {
            const ev = JSON.parse(line);
            parsedJsonLines++;
            if (ev?.type === "error" || ev?.error) {
              const msg = ev?.error?.message || ev?.error?.data?.message || ev?.data?.error?.message || ev?.message;
              if (typeof msg === "string" && msg.trim()) {
                lastCliErrorMessage = msg.trim();
              }
            }
            const part = ev?.part || ev?.data?.part || ev;
            if (part?.type === "text" && typeof part?.text === "string") {
              textChunks.push(part.text);
            } else if (part?.type === "reasoning" && typeof part?.text === "string") {
              thinkingChunks.push(part.text);
            } else if (typeof ev?.text === "string" && ev?.type === "text") {
              textChunks.push(ev.text);
            } else if (typeof ev?.content === "string" && ev?.role === "assistant") {
              textChunks.push(ev.content);
            }
          } catch {
            // Ignore non-JSON line
          }
        }

        const combinedText = (parsedJsonLines > 0 ? textChunks.join("") : stripAnsi(stdoutStr)).trim();
        const combinedThinking = thinkingChunks.join("\n").trim();

        if (lastCliErrorMessage && !combinedText) {
          throw new Error(lastCliErrorMessage);
        }
        if (!combinedText) {
          const cleanErr = stripAnsi(stderrStr).trim();
          if (cleanErr) lastCliErrorMessage = cleanErr.slice(0, 320);
          return null;
        }
        const extracted = extractThinkingAndContent(combinedText, combinedThinking);
        return {
          content: extracted.content || combinedText,
          thinking: extracted.thinking || combinedThinking || undefined,
        };
      };

      // When user has not entered an explicit manual key/OAuth, try concurrent `opencode serve` via fast HTTP session first, then local CLI
      if (!cred.isManualApiKey && !cred.isOAuth) {
        const srvStatus = await openCodeRuntime.getServerStatus();
        const activeServeUrl = srvStatus?.externalServerUrl;
        if (activeServeUrl && (srvStatus.mode === "managed-opencode-serve" || srvStatus.mode === "external-opencode-serve")) {
          try {
            const prefix = srvStatus.apiVersion === "v2" ? "/api" : "";
            const sRes = await fetch(`${activeServeUrl}${prefix}/session`, {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ title: `proxy-${cleanModel}` }),
              signal: AbortSignal.timeout(4000),
            });
            if (sRes.ok) {
              const sJson: any = await sRes.json().catch(() => null);
              const sid = sJson?.id ? String(sJson.id) : "";
              if (sid) {
                const combinedPrompt = workingMessages
                  .map((m) => `${m.role === "system" ? "[System]\n" : m.role === "assistant" ? "[Assistant]\n" : ""}${m.content}`)
                  .join("\n\n");
                const msgUrl =
                  srvStatus.apiVersion === "v2"
                    ? `${activeServeUrl}/api/session/${encodeURIComponent(sid)}/prompt`
                    : `${activeServeUrl}/session/${encodeURIComponent(sid)}/message`;
                const msgBody =
                  srvStatus.apiVersion === "v2"
                    ? { agent: "build", model: `opencode/${cleanModel}`, parts: [{ type: "text", text: combinedPrompt }] }
                    : { agent: "build", model: { providerID: "opencode", modelID: cleanModel }, parts: [{ type: "text", text: combinedPrompt }] };
                const mRes = await fetch(msgUrl, {
                  method: "POST",
                  headers: { "Content-Type": "application/json" },
                  body: JSON.stringify(msgBody),
                });
                await fetch(`${activeServeUrl}${prefix}/session/${encodeURIComponent(sid)}`, { method: "DELETE" }).catch(() => {});
                if (mRes.ok) {
                  const mJson: any = await mRes.json().catch(() => null);
                  const parts: any[] = Array.isArray(mJson?.parts) ? mJson.parts : [];
                  const txt = parts.filter((p) => p?.type === "text" && typeof p.text === "string").map((p) => p.text).join("").trim();
                  const reasoningTxt = parts.filter((p) => p?.type === "reasoning" && typeof p.text === "string").map((p) => p.text).join("\n").trim();
                  if (txt && !mJson?.info?.error) {
                    const serveRenew = computeOpenCodeRenewWindow();
                    const extractedServe = extractThinkingAndContent(txt, reasoningTxt);
                    lastOpenCodeQuotaState = {
                      responding: true,
                      status: "active",
                      model: cleanModel,
                      authSource: "public",
                      checkedAt: Date.now(),
                      httpStatus: 200,
                      message: "النموذج متصل ويرد فعلياً عبر خادم OpenCode المتزامن (الوضع العام بدون مفتاح).",
                      replyPreview: (extractedServe.content || txt).slice(0, 80),
                      retryAfterSec: null,
                      renewsAt: serveRenew.renewsAt,
                      renewsAtIso: serveRenew.renewsAtIso,
                    };
                    return res.status(200).json({
                      model: `opencode/${cleanModel}`,
                      choices: [{ message: { role: "assistant", content: extractedServe.content || txt } }],
                      _midadMeta: {
                        thinking: extractedServe.thinking || reasoningTxt || undefined,
                        sources: webSources.length > 0 ? webSources : undefined,
                        searchQueries: searchQueries.length > 0 ? searchQueries : undefined,
                        webSearchUsed: !!enableWebSearch,
                        deepThinkingUsed: !!enableDeepThinking,
                        authSource: "public",
                        quotaInfo: serveRenew,
                      },
                    });
                  }
                }
              }
            }
          } catch (serveErr: any) {
            console.warn("[OpenCode Proxy] Concurrent serve execution fell back:", serveErr?.message || serveErr);
          }
        }
      }

      const cliAvailable = await hasOpenCodeCliBinary();
      if (!cred.isManualApiKey && !cred.isOAuth && cliAvailable) {
        try {
          const cliRes = await tryLocalOpenCodeCli();
          if (cliRes?.content) {
            const cliRenew = computeOpenCodeRenewWindow();
            lastOpenCodeQuotaState = {
              responding: true,
              status: "active",
              model: cleanModel,
              authSource: "opencode_cli",
              checkedAt: Date.now(),
              httpStatus: 200,
              message: "النموذج متصل ويرد فعلياً عبر أداة opencode المحلية.",
              replyPreview: cliRes.content.slice(0, 80),
              retryAfterSec: null,
              renewsAt: cliRenew.renewsAt,
              renewsAtIso: cliRenew.renewsAtIso,
            };
            return res.status(200).json({
              model: `opencode/${cleanModel}`,
              choices: [{ message: { role: "assistant", content: cliRes.content } }],
              _midadMeta: {
                thinking: cliRes.thinking,
                sources: webSources.length > 0 ? webSources : undefined,
                searchQueries: searchQueries.length > 0 ? searchQueries : undefined,
                webSearchUsed: !!enableWebSearch,
                deepThinkingUsed: !!enableDeepThinking,
                authSource: "opencode_cli",
                quotaInfo: cliRenew,
              },
            });
          }
        } catch (cliErr: any) {
          console.warn("[OpenCode CLI] Direct execution fell back to OpenCode Inference HTTP:", lastCliErrorMessage || cliErr?.message || cliErr);
        }
      }

      // Per official OpenCode v2 (`packages/core/src/plugin/provider/opencode.ts` & `session/model-request.ts`):
      // When no explicit key/OAuth exists and free models aren't disabled, use `Bearer public` + v2 User-Agent & x-opencode-* headers.
      if (!cred.apiKey && cred.disableFreeModels) {
        return res.status(401).json({
          error: { message: "النماذج المجانية لـ OpenCode معطّلة عبر OPENCODE_DISABLE_FREE_MODELS." },
        });
      }

      const authToken = (useCustomTunnel && cred.proxyKey) ? cred.proxyKey : (cred.apiKey || "public");
      const headers = buildOpenCodeHeaders(authToken, cred.orgId);

      const targetMaxTokens = Number(max_tokens) > 0 ? Number(max_tokens) : undefined;
      const upstreamTimeoutMs = 0;
      let thinkingTrace = "";
      let finalUpstream: { ok: boolean; status: number; data: any; retryAfterSec?: number; serverDateMs?: number } | null = null;

      if (enableDeepThinking && response_format?.type !== "json_object") {
        // Avoid doubling free-tier requests (which rapidly exhausts OpenCode's strict free quota);
        // for free models use single-shot structured thinking inside <think>...</think>.
        if (modelMeta.isFree && !cred.hasEnvKey) {
          const sysIdx = workingMessages.findIndex((m) => m.role === "system");
          const thinkGuide = "\n\nفكّر بتعمق ومنهجية داخل وسوم <think>...</think> قبل صياغة الإجابة النهائية الواضحة والموثّقة.";
          if (sysIdx !== -1) {
            workingMessages[sysIdx] = { ...workingMessages[sysIdx], content: workingMessages[sysIdx].content + thinkGuide };
          } else {
            workingMessages.unshift({
              role: "system",
              content: "أنت باحث وعقل تحليلي متعمق." + thinkGuide,
            });
          }
        } else {
          const stage1Result = await callOpenCodeUpstream(
            modelMeta,
            headers,
            [
              {
                role: "system",
                content: "أنت عقل تحليلي متعمق متخصص في التفكير المنهجي والتدقيق العلمي قبل صياغة الإجابة النهائية.",
              },
              {
                role: "user",
                content:
                  `حلّل بعمق سؤال المستخدم التالي وحدد الأدلة والنقاط الجوهرية والمحاذير العلمية باللغة العربية قبل الإجابة النهائية:\n\n${rawUserText}`,
              },
            ],
            { temperature, max_tokens: targetMaxTokens, timeoutMs: upstreamTimeoutMs }
          );
          if (stage1Result.ok) {
            const s1Msg = stage1Result.data?.choices?.[0]?.message;
            const extracted1 = extractThinkingAndContent(s1Msg?.content || "", s1Msg?.reasoning_content || "");
            thinkingTrace = [extracted1.thinking, extracted1.content].filter(Boolean).join("\n\n").trim();
          } else if (stage1Result.status === 429 || stage1Result.status === 402 || stage1Result.status === 401) {
            finalUpstream = stage1Result;
          }
        }
      }

      if (thinkingTrace) {
        const lastIdx = workingMessages.map((m) => m.role).lastIndexOf("user");
        if (lastIdx !== -1) {
          workingMessages[lastIdx] = {
            ...workingMessages[lastIdx],
            content: `${workingMessages[lastIdx].content}\n\n=== خلاصة التفكير المسبق ===\n${thinkingTrace}\n=== قدّم الإجابة النهائية المتكاملة ===`,
          };
        }
      }

      if (!finalUpstream) {
        finalUpstream = await callOpenCodeUpstream(modelMeta, headers, workingMessages, {
          temperature,
          max_tokens: targetMaxTokens,
          response_format,
          timeoutMs: upstreamTimeoutMs,
        });
      }

      if (
        !finalUpstream.ok &&
        cred.customBaseUrl &&
        modelMeta.recommendedApi !== "chat-completions" &&
        (finalUpstream.status === 404 || finalUpstream.status === 405 || finalUpstream.status === 501)
      ) {
        finalUpstream = await callOpenCodeUpstream(
          { ...modelMeta, recommendedApi: "chat-completions" },
          headers,
          workingMessages,
          {
            temperature,
            max_tokens: targetMaxTokens,
            response_format,
            timeoutMs: upstreamTimeoutMs,
          }
        );
      }

      let activeMeta: OpenCodeModelMeta = modelMeta;
      let activeHeaders: Record<string, string> = headers;
      if (
        !finalUpstream.ok &&
        useCustomTunnel &&
        (finalUpstream.status === 502 ||
          finalUpstream.status === 504 ||
          finalUpstream.status === 530 ||
          finalUpstream.data?.error?.type === "NetworkError" ||
          finalUpstream.data?.error?.type === "TimeoutError" ||
          finalUpstream.data?.error?.type === "UpstreamHtmlError")
      ) {
        console.warn("[OpenCode Proxy] Custom tunnel unreachable/HTML, falling back directly to opencode.ai:", finalUpstream.status);
        activeMeta = baseMeta;
        activeHeaders = buildOpenCodeHeaders(cred.apiKey || "public", cred.orgId);
        finalUpstream = await callOpenCodeUpstream(activeMeta, activeHeaders, workingMessages, {
          temperature,
          max_tokens: targetMaxTokens,
          response_format,
          timeoutMs: 0,
        });
      }

      if (
        !finalUpstream.ok &&
        cred.apiKey &&
        activeMeta.goBaseUrl &&
        activeMeta.goBaseUrl !== activeMeta.baseUrl &&
        (finalUpstream.status === 402 || finalUpstream.status === 429)
      ) {
        const goAttempt = await callOpenCodeUpstream(
          { ...activeMeta, baseUrl: activeMeta.goBaseUrl },
          activeHeaders,
          workingMessages,
          {
            temperature,
            max_tokens: targetMaxTokens,
            response_format,
            timeoutMs: upstreamTimeoutMs,
          }
        );
        if (goAttempt.ok) {
          finalUpstream = goAttempt;
        } else if (finalUpstream.status === 402 && goAttempt.status !== 403 && goAttempt.status !== 404 && goAttempt.status !== 400) {
          finalUpstream = goAttempt;
        }
      }

      // If an explicit free account key failed with 429/401 on a free model, try anonymous `Bearer public` without org headers
      // (Skip silent public fallback if user explicitly entered a manual API key and got 401 so they see the real key validation error)
      let effectiveAuthSource: string = cred.isManualApiKey ? "api_key" : cred.isOAuth ? "oauth" : cred.source;
      const usedToken = activeHeaders.Authorization?.replace(/^Bearer\s+/i, "") || "public";
      if (
        !finalUpstream.ok &&
        usedToken !== "public" &&
        activeMeta.isFree &&
        !cred.disableFreeModels &&
        !(cred.isManualApiKey && finalUpstream.status === 401) &&
        (finalUpstream.status === 429 || finalUpstream.status === 401)
      ) {
        const publicHeaders: Record<string, string> = {
          ...activeHeaders,
          Authorization: "Bearer public",
        };
        delete publicHeaders["x-org-id"];
        delete publicHeaders["x-opencode-org-id"];
        const publicAttempt = await callOpenCodeUpstream(activeMeta, publicHeaders, workingMessages, {
          temperature,
          max_tokens: targetMaxTokens,
          response_format,
          timeoutMs: upstreamTimeoutMs,
        });
        if (publicAttempt.ok) {
          effectiveAuthSource = "public";
          finalUpstream = publicAttempt;
        } else if (!finalUpstream.ok && !cred.isOAuth && !cred.isManualApiKey && publicAttempt.status !== 401) {
          effectiveAuthSource = "public";
          finalUpstream = publicAttempt;
        }
      }

      // If HTTP failed and local opencode CLI is available (and wasn't already tried above), try it as fallback
      if (!finalUpstream.ok && cliAvailable && (cred.hasEnvKey || useCustomTunnel)) {
        try {
          const cliRes = await tryLocalOpenCodeCli();
          if (cliRes?.content) {
            const cliRenew = computeOpenCodeRenewWindow();
            lastOpenCodeQuotaState = {
              responding: true,
              status: "active",
              model: cleanModel,
              authSource: "opencode_cli",
              checkedAt: Date.now(),
              httpStatus: 200,
              message: "النموذج متصل ويرد فعلياً عبر أداة opencode المحلية.",
              replyPreview: cliRes.content.slice(0, 80),
              retryAfterSec: null,
              renewsAt: cliRenew.renewsAt,
              renewsAtIso: cliRenew.renewsAtIso,
            };
            return res.status(200).json({
              model: `opencode/${cleanModel}`,
              choices: [{ message: { role: "assistant", content: cliRes.content } }],
              _midadMeta: {
                thinking: cliRes.thinking,
                sources: webSources.length > 0 ? webSources : undefined,
                searchQueries: searchQueries.length > 0 ? searchQueries : undefined,
                webSearchUsed: !!enableWebSearch,
                deepThinkingUsed: !!enableDeepThinking,
                authSource: "opencode_cli",
                quotaInfo: cliRenew,
              },
            });
          }
        } catch {
          // Proceed to return HTTP/CLI error
        }
      }

      if (!finalUpstream.ok) {
        const rawErrMsg =
          finalUpstream.data?.error?.message ||
          finalUpstream.data?.message ||
          `فشل الاتصال بنموذج OpenCode (${cleanModel})`;
        const errType = finalUpstream.data?.error?.type || "";
        const usedPublic = effectiveAuthSource === "public" || !cred.apiKey;
        const renew = computeOpenCodeRenewWindow(finalUpstream.serverDateMs, finalUpstream.retryAfterSec);
        const remText = formatOpenCodeRemainingArabic(renew.remainingSec);
        const utcLabel = renew.renewsAtIso.replace("T", " ").slice(0, 16) + " UTC";
        const resetHint =
          typeof finalUpstream.retryAfterSec === "number" && finalUpstream.retryAfterSec > 0
            ? ` (تتجدد الحصة ${remText} — في ${utcLabel})`
            : "";

        const cliNote = cliAvailable
          ? lastCliErrorMessage
            ? ` كما أرجعت أداة opencode المحلية على جهازك نفس الرفض: (${lastCliErrorMessage}).`
            : " ولم يُرجع تشغيل opencode المحلي استجابة مختلفة."
          : "";

        const friendlyMsg =
          errType === "FreeUsageLimitError" || finalUpstream.status === 429
            ? !usedPublic
              ? cred.isManualApiKey
                ? `مفتاح OpenCode المحفوظ صالح ومقبول (بدون رصيد Zen مدفوع أو اشتراك Go)، لكن خادم opencode.ai رفض الطلب المجاني من هذا الخادم السحابي بـ FreeUsageLimitError${resetHint}: (${rawErrMsg}).${cliNote} قد يعمل نفس المفتاح من جهازك المحلي، أما من الخادم السحابي فيتطلب رصيد Zen / اشتراك Go أو انتظار التصفير أو التبديل لمزود مجاني آخر.`
                : cred.isOAuth
                  ? `حسابك في OpenCode متصل ومصادق بنجاح${cred.oauthEmail ? ` (${cred.oauthEmail})` : ""}، لكن خادم OpenCode نفسه يفرض حالياً حد الاستخدام المجاني على هذا الحساب/الشبكة للنماذج المجانية${resetHint}: (${rawErrMsg}).${cliNote} هذا القيد يفرضه خادم opencode.ai على الفئة المجانية؛ يتطلب الاستمرار انتظار التصفير اليومي (00:00 UTC)، أو شحن رصيد Zen / الاشتراك في OpenCode Go على نفس الحساب، أو التبديل مؤقتاً إلى مزود مجاني آخر مثل Groq أو OpenRouter أو Pollinations.`
                  : `تم التوثيق بمفتاح الخادم (${cred.source === "env" ? "OPENCODE_API_KEY" : cred.source})، لكن الفئة المجانية لدى OpenCode وصلت حد الاستخدام المؤقت${resetHint}: (${rawErrMsg}).${cliNote} يتطلب الاستمرار رصيد Zen أو اشتراك OpenCode Go، أو التبديل لمزود مجاني آخر.`
              : `وصلت حصة الاستخدام المجاني المجهول (Bearer public) لدى OpenCode إلى حدها الأقصى حالياً${resetHint}: (${rawErrMsg}).${cliNote}`
            : finalUpstream.status === 402
              ? `حساب OpenCode المرتبط لا يملك رصيداً كافياً أو اشتراك Go/Zen لهذا النموذج (${cleanModel}): ${rawErrMsg}`
              : errType === "AuthError" || finalUpstream.status === 401
                ? !usedPublic
                  ? cred.isManualApiKey
                    ? `مفتاح OpenCode المدخل غير صالح أو منتهي الصلاحية (${rawErrMsg}). يرجى إدخال مفتاح API صحيح من الإعدادات.`
                    : cred.isOAuth
                      ? `انتهت جلسة تسجيل الدخول في OpenCode أو لم تعد صالحة (${rawErrMsg}). يرجى إعادة تسجيل الدخول بحساب OpenCode من الإعدادات.`
                      : `فشل توثيق مفتاح OpenCode للوصول إلى (${cleanModel}): ${rawErrMsg}`
                  : `النموذج (${cleanModel}) غير مدرج ضمن الفئة المجانية المجهولة؛ اختر أحد النماذج المجانية مثل big-pickle أو *-free.`
                : rawErrMsg;

        lastOpenCodeQuotaState = {
          responding: false,
          status:
            errType === "FreeUsageLimitError" || finalUpstream.status === 429
              ? "quota_exhausted"
              : finalUpstream.status === 402
                ? "insufficient_balance"
                : errType === "AuthError" || finalUpstream.status === 401
                  ? "auth_error"
                  : "error",
          model: cleanModel,
          authSource: effectiveAuthSource,
          checkedAt: Date.now(),
          httpStatus: finalUpstream.status || 502,
          errorType: errType || null,
          message: friendlyMsg,
          replyPreview: null,
          retryAfterSec: finalUpstream.retryAfterSec ?? renew.remainingSec,
          renewsAt: renew.renewsAt,
          renewsAtIso: renew.renewsAtIso,
        };

        return res.status(finalUpstream.status || 502).json({
          error: {
            message: friendlyMsg,
            type: errType || undefined,
            upstreamStatus: finalUpstream.status,
            retryAfterSec: finalUpstream.retryAfterSec ?? renew.remainingSec,
            renewsAt: renew.renewsAt,
            renewsAtIso: renew.renewsAtIso,
          },
        });
      }

      const choiceObj = finalUpstream.data?.choices?.[0];
      const choiceMsg = choiceObj?.message;
      if (choiceMsg && typeof choiceMsg.content === "string") {
        let contStep = 0;
        let finishReason = String(choiceObj?.finish_reason || "");
        while (finishReason === "length" && response_format?.type !== "json_object" && choiceMsg.content.trim() && contStep < 3) {
          contStep++;
          const contMsgs = [
            ...workingMessages,
            { role: "assistant", content: choiceMsg.content },
            { role: "user", content: "أكمل رسالتك مباشرة من آخر كلمة توقفت عندها تماماً دون إعادة أو مقدمة." },
          ];
          const contAttempt = await callOpenCodeUpstream(activeMeta, activeHeaders, contMsgs, {
            temperature,
            max_tokens: targetMaxTokens,
            response_format,
            timeoutMs: upstreamTimeoutMs,
          }).catch(() => null);
          if (!contAttempt?.ok) break;
          const contChoice = contAttempt.data?.choices?.[0];
          const contText = typeof contChoice?.message?.content === "string" ? contChoice.message.content : "";
          if (!contText.trim()) break;
          choiceMsg.content = mergeContinuedText(choiceMsg.content, contText);
          finishReason = String(contChoice?.finish_reason || "");
        }

        const extractedFinal = extractThinkingAndContent(
          choiceMsg.content,
          choiceMsg.reasoning_content || choiceMsg.reasoning || ""
        );
        if (extractedFinal.thinking) {
          thinkingTrace = thinkingTrace ? `${thinkingTrace}\n\n${extractedFinal.thinking}` : extractedFinal.thinking;
        }
        choiceMsg.content = extractedFinal.content || choiceMsg.content;
        if (!choiceMsg.content.trim() && thinkingTrace) {
          choiceMsg.content = thinkingTrace;
          thinkingTrace = "";
        }
      }

      const okRenew = computeOpenCodeRenewWindow(finalUpstream.serverDateMs);
      lastOpenCodeQuotaState = {
        responding: true,
        status: "active",
        model: cleanModel,
        authSource: effectiveAuthSource,
        checkedAt: Date.now(),
        httpStatus: finalUpstream.status || 200,
        message: "النموذج متصل ويرد فعلياً بالجلسة الحالية.",
        replyPreview: typeof choiceMsg?.content === "string" ? choiceMsg.content.slice(0, 80) : "OK",
        retryAfterSec: null,
        renewsAt: okRenew.renewsAt,
        renewsAtIso: okRenew.renewsAtIso,
      };

      return res.status(200).json({
        ...finalUpstream.data,
        model: `opencode/${cleanModel}`,
        _midadMeta: {
          thinking: thinkingTrace || undefined,
          sources: webSources.length > 0 ? webSources : undefined,
          searchQueries: searchQueries.length > 0 ? searchQueries : undefined,
          webSearchUsed: !!enableWebSearch,
          deepThinkingUsed: !!enableDeepThinking,
          authSource: effectiveAuthSource,
          quotaInfo: okRenew,
        },
      });
    } catch (error: any) {
      const isTimeout = error?.name === "TimeoutError" || error?.name === "AbortError";
      console.warn("[OpenCode Proxy] Warning:", error?.message || error);
      return res.status(isTimeout ? 504 : 500).json({
        error: {
          message: isTimeout
            ? "انتهت مهلة الاتصال بمزود OpenCode أو النفق المخصص؛ يرجى المحاولة مجدداً."
            : error?.message || "OpenCode proxy internal error",
        },
      });
    }
  });

  // Genuine Proxy endpoint with Real Live Web Search & Real Deep Thinking for ALL Providers
  const DEFAULT_PROXY_BASE_URLS: Record<string, string> = {
    openrouter: "https://openrouter.ai/api/v1",
    kilogateway: "https://api.kilo.ai/api/gateway",
    pollinations_text: "https://text.pollinations.ai/openai",
    groq: "https://api.groq.com/openai/v1",
    deepseek: "https://api.deepseek.com/v1",
    mistral: "https://api.mistral.ai/v1",
    routeway: "https://api.routeway.ai/v1",
    huggingface: "https://router.huggingface.co/v1",
    opencode: "https://opencode.ai/inference/openai/v1",
  };

  const ALLOWED_PROVIDER_HOSTS = new Set([
    "openrouter.ai",
    "api.kilo.ai",
    "ai-gateway.kilo.ai",
    "text.pollinations.ai",
    "image.pollinations.ai",
    "gen.pollinations.ai",
    "api.groq.com",
    "api.deepseek.com",
    "api.mistral.ai",
    "api.routeway.ai",
    "router.huggingface.co",
    "api-inference.huggingface.co",
    "opencode.ai",
  ]);

  app.post("/api/proxy/:provider", async (req, res) => {
    const { provider } = req.params;
    const { baseURL, apiKey, endpoint, enableWebSearch, enableDeepThinking, searchQuery, disableAutoFallback, ...upstreamBody } = req.body || {};

    const defaultBase = DEFAULT_PROXY_BASE_URLS[provider];
    let resolvedInitialBaseURL = defaultBase || "";
    if (typeof baseURL === "string" && baseURL.trim()) {
      const parsedBase = isSafeExternalUrl(baseURL.trim());
      if (!parsedBase || !ALLOWED_PROVIDER_HOSTS.has(parsedBase.hostname.toLowerCase())) {
        return res.status(400).json({ error: { message: "Untrusted or invalid provider baseURL." } });
      }
      resolvedInitialBaseURL = parsedBase.toString().replace(/\/+$/, "");
    }
    if (!resolvedInitialBaseURL) {
      return res.status(400).json({ error: "baseURL is required" });
    }

    const { key: finalKey, source: keySource } = resolveProviderApiKey(provider, apiKey, req.headers.authorization);

    // If user configured a Pollinations key (app/bearer/env), upgrade pollinations_text to official gen.pollinations.ai
    if (provider === "pollinations_text" && finalKey && resolvedInitialBaseURL.includes("text.pollinations.ai")) {
      resolvedInitialBaseURL = "https://gen.pollinations.ai/v1";
    }

    try {
      const isImageRequest = !!upstreamBody.prompt && !upstreamBody.messages;
      let resolvedBaseURL = resolvedInitialBaseURL;
      if (provider === "huggingface" && !isImageRequest) {
        resolvedBaseURL = "https://router.huggingface.co/v1";
      }

      const defaultEndpoint = endpoint || (isImageRequest ? "/images/generations" : "/chat/completions");
      const fullURL =
        resolvedBaseURL.includes("/images/generations") ||
        resolvedBaseURL.includes("/chat/completions") ||
        resolvedBaseURL.includes("/completions") ||
        resolvedBaseURL === "https://text.pollinations.ai/openai"
          ? resolvedBaseURL
          : `${resolvedBaseURL}${defaultEndpoint}`;

      const headers: Record<string, string> = {
        "Content-Type": "application/json",
        "Authorization": `Bearer ${finalKey || "public"}`,
        "HTTP-Referer": (req.headers.origin as string) || (req.headers.referer as string) || process.env.APP_URL || "https://ais-pre-dku4ddxeorkn5fkujnbkqg-488364825518.europe-west2.run.app",
        "X-Title": "Midad Al Rahman",
      };

      if (isImageRequest || !Array.isArray(upstreamBody.messages)) {
        const upstream = await callOpenAICompatible(fullURL, headers, upstreamBody);
        if (!upstream.ok && !finalKey) {
          const promptStr = String(upstreamBody.prompt || "").trim();
          if (promptStr) {
            const imgUrl = `https://image.pollinations.ai/prompt/${encodeURIComponent(promptStr)}?width=1024&height=1024&model=flux&nologo=true&enhance=true`;
            return res.status(200).json({ data: [{ url: imgUrl }], authSource: "public" });
          }
        }
        return res.status(upstream.status).json(upstream.data);
      }

      // Keyless / Anonymous / Bearer public execution path when user set no key in app settings or env
      // (Works seamlessly in both Auto-Fallback and Strict Mode)
      if (!finalKey) {
        // Pre-enrich messages with live web search & deep thinking so Anonymous/Kilo/Public probes support all features natively
        const anonMessages: any[] = upstreamBody.messages.map((m: any) => ({ ...m }));
        let anonSources: WebSearchResult[] = [];
        let anonSearchQueries: string[] = [];
        const lastAnonUser = [...anonMessages].reverse().find((m) => m.role === "user");
        const anonUserText = typeof lastAnonUser?.content === "string" ? lastAnonUser.content : "";

        if (enableWebSearch && anonUserText.trim()) {
          try {
            const sOut = await performWebSearch(searchQuery || anonUserText);
            if (sOut.query) anonSearchQueries.push(sOut.query);
            anonSources = sOut.results;
            if (anonSources.length > 0) {
              const formatted = anonSources
                .map((s, idx) => `[${idx + 1}] ${s.title}\nالرابط: ${s.url}\nالملخص: ${s.snippet || "—"}`)
                .join("\n\n");
              const webBlock =
                `\n\n=== نتائج بحث الويب الحية للاستعلام: "${sOut.query}" ===\n${formatted}\n` +
                `=== تعليمات التوثيق ===\n- استند إلى نتائج البحث الحية أعلاه ووثّق المراجع بصيغة Markdown [العنوان](الرابط) دون اختلاق روابط.`;
              const sysIdx = anonMessages.findIndex((m) => m.role === "system");
              if (provider !== "routeway" && sysIdx !== -1) {
                anonMessages[sysIdx] = { ...anonMessages[sysIdx], content: `${anonMessages[sysIdx].content}${webBlock}` };
              } else {
                const lastUIdx = anonMessages.map((m) => m.role).lastIndexOf("user");
                if (lastUIdx !== -1) {
                  anonMessages[lastUIdx] = { ...anonMessages[lastUIdx], content: `${anonMessages[lastUIdx].content}${webBlock}` };
                }
              }
            }
          } catch {
            // ignore search failure
          }
        }

        if (enableDeepThinking && upstreamBody.response_format?.type !== "json_object") {
          const thinkNote = "\n\n[تعليمات التفكير العميق]: فكّر بمنهجية وتحليل متعمق داخل وسوم <think>...</think> أولاً ثم قدّم الإجابة النهائية الواضحة والمنظمة.";
          const sysIdx = anonMessages.findIndex((m) => m.role === "system");
          if (provider !== "routeway" && sysIdx !== -1) {
            anonMessages[sysIdx] = { ...anonMessages[sysIdx], content: `${anonMessages[sysIdx].content}${thinkNote}` };
          } else {
            const lastUIdx = anonMessages.map((m) => m.role).lastIndexOf("user");
            if (lastUIdx !== -1) {
              anonMessages[lastUIdx] = { ...anonMessages[lastUIdx], content: `${anonMessages[lastUIdx].content}${thinkNote}` };
            }
          }
        }

        // Anonymous Gateway path (`Authorization: Bearer anonymous`) for Kilo Gateway & OpenRouter
        if (provider === "kilogateway" || provider === "openrouter") {
          const anonUrls =
            provider === "kilogateway"
              ? ["https://api.kilo.ai/api/gateway/chat/completions", "https://api.kilo.ai/api/openrouter/chat/completions"]
              : ["https://api.kilo.ai/api/openrouter/chat/completions", "https://api.kilo.ai/api/gateway/chat/completions"];
          const anonHeaders: Record<string, string> = {
            "Content-Type": "application/json",
            Authorization: "Bearer anonymous",
            "HTTP-Referer": "https://kilocode.ai",
            "X-Title": "Midad Al Rahman",
          };
          const requestedModelStr = String(upstreamBody.model || "").trim();
          const candidateModels: string[] = [];
          if (requestedModelStr) candidateModels.push(requestedModelStr);
          if (!disableAutoFallback || provider === "openrouter") {
            for (const fModel of [
              "nvidia/nemotron-3.5-lightning:free",
              "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
              "openrouter/free",
              "nvidia/nemotron-3.5-super-vl:free",
              "reflection/beam-free",
            ]) {
              if (!candidateModels.includes(fModel)) candidateModels.push(fModel);
            }
          }

          for (const targetUrl of anonUrls) {
            for (const candModel of candidateModels) {
              const probeRes = await callOpenAICompatible(
                targetUrl,
                anonHeaders,
                {
                  model: candModel,
                  messages: anonMessages,
                  ...(typeof upstreamBody.temperature === "number" ? { temperature: upstreamBody.temperature } : {}),
                  ...(Number(upstreamBody.max_tokens) > 0 ? { max_tokens: Number(upstreamBody.max_tokens) } : {}),
                  ...(upstreamBody.response_format ? { response_format: upstreamBody.response_format } : {}),
                },
                30000
              );
              if (probeRes.ok && probeRes.data?.choices?.[0]?.message) {
                const pChoice = probeRes.data.choices[0];
                const pMsg = pChoice.message;
                let pContent = typeof pMsg.content === "string" ? pMsg.content : "";
                let pReasoning =
                  typeof pMsg.reasoning_content === "string"
                    ? pMsg.reasoning_content
                    : typeof pMsg.reasoning === "string"
                      ? pMsg.reasoning
                      : "";
                let pFinish = String(pChoice.finish_reason || "");
                let pCont = 0;
                while (
                  pFinish === "length" &&
                  upstreamBody.response_format?.type !== "json_object" &&
                  (pContent.trim() || pReasoning.trim()) &&
                  pCont < 3
                ) {
                  pCont++;
                  const nextProbe = await callOpenAICompatible(
                    targetUrl,
                    anonHeaders,
                    {
                      model: candModel,
                      messages: [
                        ...anonMessages,
                        { role: "assistant", content: pContent.trim() ? pContent : pReasoning },
                        { role: "user", content: "أكمل رسالتك مباشرة من آخر كلمة توقفت عندها تماماً دون إعادة أو مقدمة." },
                      ],
                      ...(typeof upstreamBody.temperature === "number" ? { temperature: upstreamBody.temperature } : {}),
                      ...(Number(upstreamBody.max_tokens) > 0 ? { max_tokens: Number(upstreamBody.max_tokens) } : {}),
                    },
                    30000
                  ).catch(() => null);
                  if (!nextProbe?.ok) break;
                  const nChoice = nextProbe.data?.choices?.[0];
                  const nText = typeof nChoice?.message?.content === "string" ? nChoice.message.content : "";
                  if (!nText.trim()) break;
                  pContent = mergeContinuedText(pContent, nText);
                  pFinish = String(nChoice?.finish_reason || "");
                }

                const extAnon = extractThinkingAndContent(pContent, pReasoning);
                pMsg.content = extAnon.content || extAnon.thinking || pContent;
                const finalAnonThinking = extAnon.content ? extAnon.thinking : "";
                pChoice.finish_reason = "stop";
                if (pMsg.content.trim()) {
                  return res.status(200).json({
                    ...probeRes.data,
                    _midadMeta: {
                      thinking: finalAnonThinking || undefined,
                      sources: anonSources.length > 0 ? anonSources : undefined,
                      searchQueries: anonSearchQueries.length > 0 ? anonSearchQueries : undefined,
                      webSearchUsed: !!enableWebSearch,
                      deepThinkingUsed: !!enableDeepThinking,
                      authSource: "anonymous",
                      keylessBackend: provider === "kilogateway" ? "kilo-gateway-anonymous" : "kilo-openrouter-anonymous",
                      upstreamAnonymousAccepted: true,
                    },
                  });
                }
              }
              if (disableAutoFallback && candModel === requestedModelStr && provider === "kilogateway") {
                // On strict kilogateway, if the requested model failed with 429 try backup URL once before next step
                break;
              }
            }
          }
        }

        if (provider !== "pollinations_text") {
          // Try upstream once with Authorization: Bearer public in case provider accepts public tokens
          const publicProbe = await callOpenAICompatible(
            fullURL,
            headers,
            {
              model: upstreamBody.model,
              messages: anonMessages,
              ...(typeof upstreamBody.temperature === "number" ? { temperature: upstreamBody.temperature } : {}),
              ...(Number(upstreamBody.max_tokens) > 0 ? { max_tokens: Number(upstreamBody.max_tokens) } : {}),
            },
            12000
          );
          if (publicProbe.ok && publicProbe.data?.choices?.[0]?.message?.content) {
            const pChoice = publicProbe.data.choices[0];
            let pContent = String(pChoice.message.content || "");
            let pFinish = String(pChoice.finish_reason || "");
            let pCont = 0;
            while (pFinish === "length" && pContent.trim() && pCont < 3) {
              pCont++;
              const nextProbe = await callOpenAICompatible(
                fullURL,
                headers,
                {
                  model: upstreamBody.model,
                  messages: [
                    ...anonMessages,
                    { role: "assistant", content: pContent },
                    { role: "user", content: "أكمل رسالتك مباشرة من آخر كلمة توقفت عندها تماماً دون إعادة أو مقدمة." },
                  ],
                  ...(typeof upstreamBody.temperature === "number" ? { temperature: upstreamBody.temperature } : {}),
                  ...(Number(upstreamBody.max_tokens) > 0 ? { max_tokens: Number(upstreamBody.max_tokens) } : {}),
                },
                30000
              ).catch(() => null);
              if (!nextProbe?.ok) break;
              const nChoice = nextProbe.data?.choices?.[0];
              const nText = typeof nChoice?.message?.content === "string" ? nChoice.message.content : "";
              if (!nText.trim()) break;
              pContent = mergeContinuedText(pContent, nText);
              pFinish = String(nChoice?.finish_reason || "");
            }
            const extPub = extractThinkingAndContent(
              pContent,
              String(pChoice.message?.reasoning_content || pChoice.message?.reasoning || "")
            );
            pChoice.message.content = extPub.content || extPub.thinking || pContent;
            pChoice.finish_reason = "stop";
            return res.status(200).json({
              ...publicProbe.data,
              _midadMeta: {
                thinking: extPub.content && extPub.thinking ? extPub.thinking : undefined,
                sources: anonSources.length > 0 ? anonSources : undefined,
                searchQueries: anonSearchQueries.length > 0 ? anonSearchQueries : undefined,
                webSearchUsed: !!enableWebSearch,
                deepThinkingUsed: !!enableDeepThinking,
                authSource: "public",
                upstreamPublicAccepted: true,
              },
            });
          }
        }

        const keylessResult = await callKeylessPublicChat({
          requestedProvider: provider,
          requestedModel: String(upstreamBody.model || ""),
          messages: upstreamBody.messages,
          temperature: upstreamBody.temperature,
          max_tokens: upstreamBody.max_tokens,
          response_format: upstreamBody.response_format,
          enableWebSearch: !!enableWebSearch,
          enableDeepThinking: !!enableDeepThinking,
          searchQuery,
        });
        return res.status(keylessResult.status || 200).json(keylessResult.data);
      }

      // Clone messages so we can enrich with live web search context safely
      const workingMessages: any[] = upstreamBody.messages.map((m: any) => ({ ...m }));
      let webSources: WebSearchResult[] = [];
      let searchQueries: string[] = [];
      let webSearchContextBlock = "";

      const lastUserMsg = [...workingMessages].reverse().find((m) => m.role === "user");
      const rawUserText = typeof lastUserMsg?.content === "string" ? lastUserMsg.content : "";

      // Step 1: Real Live Web Search if enabled
      if (enableWebSearch) {
        const queryToUse = searchQuery || rawUserText;
        console.log(`[Proxy-WebSearch] Executing live web search for ${provider}: "${queryToUse.slice(0, 80)}"`);
        const searchOutcome = await performWebSearch(queryToUse);
        if (searchOutcome.query) searchQueries.push(searchOutcome.query);
        webSources = searchOutcome.results;

        if (webSources.length > 0) {
          const formattedSources = webSources
            .map((s, idx) => `[${idx + 1}] ${s.title}\nالرابط: ${s.url}\nالملخص: ${s.snippet || "—"}`)
            .join("\n\n");

          webSearchContextBlock =
            `\n\n=== نتائج بحث الويب الحية (Live Web Search Results) للاستعلام: "${searchOutcome.query}" ===\n` +
            `${formattedSources}\n` +
            `=== تعليمات التوثيق ===\n` +
            `- استعن بنتائج البحث الحية أعلاه لتدقيق المعلومات والوقائع.\n` +
            `- إذا كانت المقتطفات مختصرة ولم تغطِ كل التفاصيل، فأكمل الإجابة بدقة من معرفتك العلمية والشرعية الموثوقة، ووثّق المراجع الفعلية الواردة أعلاه بصيغة Markdown مثل [اسم المصدر](الرابط) ولا تخترع أي رابط غير موجود أعلاه.\n`;
        } else {
          webSearchContextBlock =
            `\n\n[ملاحظة بحث الويب: تم إجراء بحث حي عن "${searchOutcome.query}" ولم يُعثر على نتائج إضافية مطابقة؛ أجب بأمانة ودقة علمية دون اختلاق مصادر.]\n`;
        }

        const injectContext = (msg: any, addition: string) => ({
          ...msg,
          content: `${typeof msg.content === "string" ? msg.content : JSON.stringify(msg.content)}${addition}`,
        });

        const sysIdx = workingMessages.findIndex((m) => m.role === "system");
        if (provider !== "routeway" && sysIdx !== -1) {
          workingMessages[sysIdx] = injectContext(workingMessages[sysIdx], webSearchContextBlock);
        } else {
          const lastUIdx = workingMessages.map((m) => m.role).lastIndexOf("user");
          if (lastUIdx !== -1) {
            workingMessages[lastUIdx] = injectContext(workingMessages[lastUIdx], webSearchContextBlock);
          }
        }
      }

      if (!upstreamBody.max_tokens || Number(upstreamBody.max_tokens) <= 0) {
        delete upstreamBody.max_tokens;
      }

      const modelName = String(upstreamBody.model || "");
      const isNativeReasoningModel =
        provider === "pollinations_text" ||
        /reasoner|r1|thinking|qwq|gpt-oss|o1|o3|deepseek-reasoning|nemotron.*reasoning|lightning/i.test(modelName);

      // Step 2: Deep Thinking Orchestration
      let thinkingTrace = "";
      let finalUpstream: { ok: boolean; status: number; data: any };

      if (enableDeepThinking && !isNativeReasoningModel && upstreamBody.response_format?.type !== "json_object") {
        // Two-pass genuine analytical reasoning pipeline for standard models
        console.log(`[Proxy-DeepThinking] Stage 1 analytical pass on ${provider}/${modelName}`);
        const analysisPrompt =
          `قم أولاً بإجراء تحليل عميق ومنهجي لسؤال المستخدم التالي قبل صياغة الإجابة النهائية:\n` +
          `1. تحليل أبعاد السؤال والمقاصد الشرعية أو العلمية فيه.\n` +
          `2. فحص المعطيات والأدلة والمصادر المتاحة${webSources.length > 0 ? " ونتائج بحث الويب الحية المرفقة" : ""}.\n` +
          `3. التحقق من الأخطاء الشائعة أو المغالطات التي يجب تجنبها.\n` +
          `4. بناء خطة منظمة وشاملة للإجابة النهائية.\n` +
          `اكتب خطوات التفكير والتحليل بوضوح وعمق باللغة العربية فقط دون كتابة الخاتمة النهائية للمستخدم.\n\n` +
          `سؤال المستخدم: ${rawUserText}` +
          (webSources.length > 0
            ? `\n\nنتائج بحث الويب:\n${webSources.map((s, i) => `[${i + 1}] ${s.title}: ${s.snippet} (${s.url})`).join("\n")}`
            : "");

        const stage1Messages = [
          {
            role: provider === "routeway" ? "user" : "system",
            content: "أنت عقل تحليلي متعمق متخصص في التفكير المنهجي والتدقيق العلمي قبل الإجابة.",
          },
          { role: "user", content: analysisPrompt },
        ];

        const stage1Payload = {
          ...upstreamBody,
          messages: stage1Messages,
          ...(Number(upstreamBody.max_tokens) > 0 ? { max_tokens: Number(upstreamBody.max_tokens) } : {}),
        };
        delete stage1Payload.response_format;

        try {
          const stage1Result = await callOpenAICompatible(fullURL, headers, stage1Payload);
          const stage1Msg = stage1Result.ok ? stage1Result.data?.choices?.[0]?.message : undefined;
          const stage1Raw = stage1Msg?.content || "";
          const stage1Reasoning = stage1Msg?.reasoning_content || stage1Msg?.reasoning || "";
          const extracted1 = extractThinkingAndContent(stage1Raw, stage1Reasoning);
          thinkingTrace = [extracted1.thinking, extracted1.content].filter(Boolean).join("\n\n").trim();
        } catch (stage1Err) {
          console.warn("[Proxy-DeepThinking] Stage 1 failed, proceeding to direct pass:", (stage1Err as any)?.message || stage1Err);
        }

        // Stage 2: Final Answer informed by Stage 1 deep analysis
        if (thinkingTrace) {
          const synthesisNote =
            `\n\n=== خلاصة التفكير التحليلي المسبق (للاستناد إليها في صياغة إجابة متقنة وعميقة) ===\n` +
            `${thinkingTrace}\n` +
            `=== قدّم الآن الإجابة النهائية الكاملة والمنظمة للمستخدم ===`;

          const stage2Messages = workingMessages.map((m, idx) =>
            idx === workingMessages.length - 1 && m.role === "user"
              ? { ...m, content: `${typeof m.content === "string" ? m.content : JSON.stringify(m.content)}${synthesisNote}` }
              : m
          );
          finalUpstream = await callOpenAICompatible(fullURL, headers, {
            ...upstreamBody,
            messages: stage2Messages,
          });
        } else {
          finalUpstream = await callOpenAICompatible(fullURL, headers, {
            ...upstreamBody,
            messages: workingMessages,
          });
        }
      } else {
        // Single pass (native reasoning models + single-slot providers like pollinations_text)
        if (enableDeepThinking && isNativeReasoningModel) {
          const isPollinationsNonNativeReasoning =
            provider === "pollinations_text" && !/^(openai|deepseek-reasoning)$/i.test(modelName);

          if (isPollinationsNonNativeReasoning && upstreamBody.response_format?.type !== "json_object") {
            const deepDirective =
              "\n\n[تعليمات إلزامية للتفكير العميق]: ابدأ إجابتك أولاً بوسوم <think>\n...تحليلك المنهجي وتقييمك للأدلة والمصادر...\n</think> باللغة العربية، ثم اكتب الإجابة النهائية المنظمة بعد وسم الإغلاق </think>.";
            const lastUIdx = workingMessages.map((m) => m.role).lastIndexOf("user");
            if (lastUIdx !== -1) {
              workingMessages[lastUIdx] = {
                ...workingMessages[lastUIdx],
                content: `${workingMessages[lastUIdx].content}${deepDirective}`,
              };
            }
          } else {
            const sysIdx = workingMessages.findIndex((m) => m.role === "system");
            const deepNote =
              "\nفكّر بعمق وتأنٍ في جميع جوانب المسألة والأدلة قبل الإجابة، ثم اكتب الإجابة النهائية الكاملة والمنظمة باللغة العربية مباشرةً دون وضع وسوم <think> داخل نص الإجابة النهائية.";
            if (sysIdx !== -1) {
              workingMessages[sysIdx] = { ...workingMessages[sysIdx], content: `${workingMessages[sysIdx].content}${deepNote}` };
            } else {
              const firstUIdx = workingMessages.findIndex((m) => m.role === "user");
              if (firstUIdx !== -1) {
                workingMessages[firstUIdx] = { ...workingMessages[firstUIdx], content: `${deepNote}\n\n${workingMessages[firstUIdx].content}` };
              }
            }
          }
        }
        finalUpstream = await callOpenAICompatible(fullURL, headers, {
          ...upstreamBody,
          messages: workingMessages,
        });
      }

      if (!finalUpstream.ok) {
        return res.status(finalUpstream.status || 500).json(finalUpstream.data);
      }

      // Extract any native reasoning_content, reasoning, or <think> tags from Stage 2 / single-pass response
      const choiceObj = finalUpstream.data?.choices?.[0];
      const choiceMsg = choiceObj?.message;
      if (choiceMsg && typeof choiceMsg.content === "string") {
        // Automatically continue if upstream stopped due to per-turn output token limit
        let contStep = 0;
        let finishReason = String(choiceObj?.finish_reason || "");
        while (finishReason === "length" && upstreamBody.response_format?.type !== "json_object" && choiceMsg.content.trim() && contStep < 3) {
          contStep++;
          const contUpstream = await callOpenAICompatible(fullURL, headers, {
            ...upstreamBody,
            messages: [
              ...workingMessages,
              { role: "assistant", content: choiceMsg.content },
              { role: "user", content: "أكمل رسالتك مباشرة من آخر كلمة توقفت عندها تماماً دون إعادة أو مقدمة." },
            ],
          }).catch(() => null);
          if (!contUpstream?.ok) break;
          const contChoice = contUpstream.data?.choices?.[0];
          const contText = typeof contChoice?.message?.content === "string" ? contChoice.message.content : "";
          if (!contText.trim()) break;
          choiceMsg.content = mergeContinuedText(choiceMsg.content, contText);
          finishReason = String(contChoice?.finish_reason || "");
        }

        const nativeReasoningField = choiceMsg.reasoning_content || choiceMsg.reasoning || "";
        const extractedFinal = extractThinkingAndContent(choiceMsg.content, nativeReasoningField);
        if (extractedFinal.thinking) {
          thinkingTrace = thinkingTrace
            ? `${thinkingTrace}\n\n${extractedFinal.thinking}`
            : extractedFinal.thinking;
        }
        choiceMsg.content = extractedFinal.content;
        if (!choiceMsg.content.trim() && thinkingTrace) {
          // If a reasoning model exhausted tokens before separating final answer, preserve text visibly
          choiceMsg.content = thinkingTrace;
          thinkingTrace = "";
        }
      }

      const enrichedResponse = {
        ...finalUpstream.data,
        _midadMeta: {
          thinking: thinkingTrace || undefined,
          sources: webSources.length > 0 ? webSources : undefined,
          searchQueries: searchQueries.length > 0 ? searchQueries : undefined,
          webSearchUsed: !!enableWebSearch,
          deepThinkingUsed: !!enableDeepThinking,
          authSource: keySource,
        },
      };

      res.status(finalUpstream.status || 200).json(enrichedResponse);
    } catch (error: any) {
      console.error(`Proxy error for ${provider}:`, error);
      res.status(500).json({ error: { message: error.message || "Internal Server Error" } });
    }
  });

  // Ensure unmatched /api/* endpoints always return JSON 404 and NEVER fall through to SPA HTML
  app.all("/api/*", (req, res) => {
    res.status(404).json({
      error: {
        type: "NotFoundError",
        message: `نقطة النهاية غير موجودة: ${req.method} ${req.originalUrl}`,
      },
    });
  });

  const httpServer = http.createServer(app);
  // Disable Node HTTP request/socket timeouts so long-running & background AI/OpenCode streams never abort
  httpServer.requestTimeout = 0;
  httpServer.timeout = 0;
  httpServer.headersTimeout = 0;
  httpServer.keepAliveTimeout = 120000;
  const serverDir = typeof __dirname !== "undefined" ? __dirname : process.cwd();
  const candidateDistPaths = [
    path.join(process.cwd(), "dist"),
    path.resolve(serverDir),
    path.resolve(serverDir, "dist"),
  ];
  const distPath =
    candidateDistPaths.find((p) => fs.existsSync(path.join(p, "index.html"))) ||
    path.join(process.cwd(), "dist");
  const isBundledServer =
    path.basename(process.argv[1] || "") === "server.cjs" ||
    (typeof __filename !== "undefined" && path.basename(__filename) === "server.cjs");
  const useProdStatic =
    (process.env.NODE_ENV === "production" || isBundledServer) &&
    fs.existsSync(path.join(distPath, "index.html"));

  const publicDir = path.join(process.cwd(), "public");
  const serializedManifest = JSON.stringify(MIDAD_PWA_MANIFEST, null, 2);

  if (!useProdStatic) {
    // Serve a compliant Service Worker & registration helper in development mode
    const devServiceWorkerCode = `
const CACHE_NAME = 'midad-pwa-v3.3.0-${Date.now()}';
self.addEventListener('install', (event) => {
  self.skipWaiting();
});
self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys().then((keys) => Promise.all(keys.map((k) => caches.delete(k)))).then(() => self.clients.claim())
  );
});
self.addEventListener('fetch', (event) => {
  if (event.request.method !== 'GET') return;
  event.respondWith(
    fetch(event.request).then((res) => {
      const clone = res.clone();
      caches.open(CACHE_NAME).then((cache) => cache.put(event.request, clone));
      return res;
    }).catch(() => caches.match(event.request))
  );
});
`.trim();

    const devRegisterSwCode = `
if ('serviceWorker' in navigator) {
  window.addEventListener('load', function () {
    navigator.serviceWorker.register('/sw.js', { scope: '/', updateViaCache: 'none' }).catch(function () {});
  });
}
`.trim();

    app.get(["/sw.js", "/dev-sw.js"], (_req, res) => {
      res.setHeader("Content-Type", "application/javascript; charset=utf-8");
      res.setHeader("Cache-Control", "no-cache, no-store, must-revalidate");
      res.setHeader("Service-Worker-Allowed", "/");
      res.send(devServiceWorkerCode);
    });

    app.get("/registerSW.js", (_req, res) => {
      res.setHeader("Content-Type", "application/javascript; charset=utf-8");
      res.setHeader("Cache-Control", "no-cache, no-store, must-revalidate");
      res.send(devRegisterSwCode);
    });

    app.get(["/manifest.webmanifest", "/manifest.json"], (_req, res) => {
      res.setHeader("Content-Type", "application/manifest+json; charset=utf-8");
      res.setHeader("Cache-Control", "no-cache");
      res.send(serializedManifest);
    });

    if (fs.existsSync(publicDir)) {
      app.use(
        express.static(publicDir, {
          index: false,
          setHeaders(res, filePath) {
            if (filePath.endsWith(".png") || filePath.endsWith(".jpg") || filePath.endsWith(".jpeg") || filePath.endsWith(".svg") || filePath.endsWith(".ico")) {
              res.setHeader("Cache-Control", "no-cache");
            }
          },
        })
      );
    }

    app.use((req, res, next) => {
      if (
        req.path.startsWith("/screenshots/") ||
        /^\/(pwa-[^/]+\.png|apple-touch-icon\.png|favicon\.ico|icon\.svg)$/i.test(req.path)
      ) {
        return res.status(404).end();
      }
      next();
    });

    const { createServer: createViteServer } = await import("vite");
    const disableHmr = process.env.DISABLE_HMR === "true" || Boolean(process.env.K_SERVICE);
    const vite = await createViteServer({
      plugins: disableHmr
        ? [
            {
              name: "disable-vite-hmr-ws",
              transform(code, id) {
                if (id.includes("vite/dist/client/client.mjs")) {
                  return code
                    .replace(
                      "await wsTransport.connect(handlers);",
                      "/* HMR disabled: WebSocket connection suppressed */ return;"
                    )
                    .replace(
                      "wsTransport.send(data);",
                      "/* HMR disabled: WebSocket send suppressed */"
                    )
                    .replace(
                      'throw new Error("send was called before connect");',
                      "return;"
                    )
                    .replace(
                      'throw new Error("invoke was called before connect");',
                      "return;"
                    );
                }
              },
            },
          ]
        : [],
      server: {
        middlewareMode: true,
        hmr: disableHmr ? false : { server: httpServer },
        ws: disableHmr ? false : undefined,
      },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    app.get(["/manifest.webmanifest", "/manifest.json"], (_req, res) => {
      const manifestFile = path.join(distPath, "manifest.webmanifest");
      res.setHeader("Content-Type", "application/manifest+json; charset=utf-8");
      res.setHeader("Cache-Control", "no-cache");
      if (fs.existsSync(manifestFile)) {
        return res.sendFile(manifestFile);
      }
      return res.send(serializedManifest);
    });

    app.get("/registerSW.js", (_req, res) => {
      const registerFile = path.join(distPath, "registerSW.js");
      res.setHeader("Content-Type", "application/javascript; charset=utf-8");
      res.setHeader("Cache-Control", "no-cache, no-store, must-revalidate");
      if (fs.existsSync(registerFile)) {
        return res.sendFile(registerFile);
      }
      return res.send(
        "if('serviceWorker'in navigator){window.addEventListener('load',function(){navigator.serviceWorker.register('/sw.js',{scope:'/',updateViaCache:'none'}).catch(function(){});});}"
      );
    });

    app.get("/dev-sw.js", (_req, res) => {
      const swFile = path.join(distPath, "sw.js");
      res.setHeader("Content-Type", "application/javascript; charset=utf-8");
      res.setHeader("Cache-Control", "no-cache, no-store, must-revalidate");
      res.setHeader("Service-Worker-Allowed", "/");
      if (fs.existsSync(swFile)) {
        return res.sendFile(swFile);
      }
      return res.status(404).end();
    });

    app.use(
      express.static(distPath, {
        setHeaders(res, filePath) {
          if (filePath.endsWith("manifest.webmanifest") || filePath.endsWith("manifest.json")) {
            res.setHeader("Content-Type", "application/manifest+json; charset=utf-8");
            res.setHeader("Cache-Control", "no-cache");
          } else if (filePath.endsWith("sw.js") || filePath.endsWith("registerSW.js")) {
            res.setHeader("Content-Type", "application/javascript; charset=utf-8");
            res.setHeader("Cache-Control", "no-cache, no-store, must-revalidate");
            res.setHeader("Service-Worker-Allowed", "/");
          } else if (filePath.endsWith("index.html")) {
            res.setHeader("Cache-Control", "no-cache, no-store, must-revalidate");
          }
        },
      })
    );
    if (fs.existsSync(publicDir)) {
      app.use(
        express.static(publicDir, {
          index: false,
        })
      );
    }
    app.get("*", (req, res) => {
      if (/\.(js|css|map|png|jpg|jpeg|gif|svg|ico|webp|woff|woff2|webmanifest|json)$/i.test(req.path)) {
        return res.status(404).end();
      }
      res.setHeader("Cache-Control", "no-cache, no-store, must-revalidate");
      res.sendFile(path.join(distPath, "index.html"));
    });
  }

  const server = httpServer.listen(PORT, "0.0.0.0", () => {
    console.log(`Server running on http://localhost:${PORT}`);
    devProdSync.start();
    openCodeRuntime.bootConcurrentServer().catch((err) => {
      console.warn("[OpenCode Runtime] Concurrent server boot notice:", err?.message || err);
    });
  });
  server.on("error", (err: any) => {
    if (err?.code === "EADDRINUSE") {
      console.error(`Port ${PORT} is already in use. Stop the previous process or set PORT=3001 in .env`);
    } else {
      console.error("Server listen error:", err);
    }
    process.exit(1);
  });
}

startServer().catch((err) => {
  console.error("Failed to start server:", err);
});
