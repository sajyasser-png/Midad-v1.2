import React, { useEffect, useState } from 'react';
import { Globe, CheckCircle2, Loader2, LogIn } from 'lucide-react';
import {
  connectPuterAuth,
  getOpenRouterPuterMode,
  isPuterJsLoaded,
  isPuterSignedIn,
  setOpenRouterPuterMode,
} from '../services/aiService';

interface PuterOpenRouterCardProps {
  compact?: boolean;
}

export const PuterOpenRouterCard: React.FC<PuterOpenRouterCardProps> = ({ compact = false }) => {
  const [puterEnabled, setPuterEnabled] = useState<boolean>(() => getOpenRouterPuterMode());
  const [signedIn, setSignedIn] = useState<boolean>(() => isPuterSignedIn());
  const [jsLoaded, setJsLoaded] = useState<boolean>(() => isPuterJsLoaded());
  const [connecting, setConnecting] = useState(false);
  const [errMsg, setErrMsg] = useState<string | null>(null);

  useEffect(() => {
    const syncStatus = () => {
      setPuterEnabled(getOpenRouterPuterMode());
      setSignedIn(isPuterSignedIn());
      setJsLoaded(isPuterJsLoaded());
    };
    syncStatus();
    const timer = window.setInterval(syncStatus, 2500);
    window.addEventListener('puter_mode_updated', syncStatus);
    return () => {
      window.clearInterval(timer);
      window.removeEventListener('puter_mode_updated', syncStatus);
    };
  }, []);

  const handleToggle = () => {
    const next = !puterEnabled;
    setOpenRouterPuterMode(next);
    setPuterEnabled(next);
    setErrMsg(null);
  };

  const handleSignIn = async () => {
    setConnecting(true);
    setErrMsg(null);
    try {
      const ok = await connectPuterAuth();
      setSignedIn(ok);
      if (ok) {
        setPuterEnabled(true);
      }
    } catch (err: any) {
      setErrMsg(err?.message || 'تعذر تسجيل الدخول عبر Puter.js.');
    } finally {
      setConnecting(false);
    }
  };

  return (
    <div
      className={`${compact ? 'p-2.5' : 'p-3'} rounded-xl bg-amber-50/80 dark:bg-[#1e1b18] border border-amber-200/70 dark:border-amber-800/50 space-y-2`}
    >
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 min-w-0">
          <Globe size={14} className="text-sky-600 dark:text-sky-400 shrink-0" />
          <span className="text-[11px] font-bold text-amber-950 dark:text-amber-100 truncate">
            بوابة Puter.js (المستخدم يدفع · بدون مفتاح)
          </span>
        </div>
        <button
          type="button"
          onClick={handleToggle}
          className={`relative shrink-0 w-9 h-5 rounded-full transition-colors ${
            puterEnabled ? 'bg-sky-600' : 'bg-amber-200 dark:bg-zinc-700'
          }`}
          dir="ltr"
          title="تفعيل أو تعطيل Puter.js لطلبات OpenRouter"
        >
          <span
            className={`block bg-white w-4 h-4 rounded-full shadow-xs transition-transform ${
              puterEnabled ? 'translate-x-4.5' : 'translate-x-0.5'
            }`}
          />
        </button>
      </div>

      <p className="text-[10px] text-amber-800/80 dark:text-amber-300/80 leading-relaxed">
        بدون مفتاح API يعمل OpenRouter تلقائياً عبر البوابة المجهولة (<code className="font-mono">Bearer anonymous</code>) للنماذج المجانية، أو فعّل Puter.js لاستدعاء مئات نماذج OpenRouter مباشرة من حسابك في Puter.
      </p>

      <div className="flex items-center justify-between gap-2 flex-wrap">
        <span className="text-[10px] font-medium flex items-center gap-1 text-amber-800 dark:text-amber-200">
          {signedIn ? (
            <>
              <CheckCircle2 size={12} className="text-emerald-600 dark:text-emerald-400" />
              متصل بحساب Puter.js
            </>
          ) : (
            <span className="opacity-75">
              {jsLoaded ? 'مكتبة Puter.js جاهزة' : 'جاري تحميل مكتبة Puter.js...'}
            </span>
          )}
        </span>

        <button
          type="button"
          onClick={handleSignIn}
          disabled={connecting || !jsLoaded}
          className="px-2.5 py-1 rounded-lg bg-sky-600 hover:bg-sky-700 disabled:opacity-50 text-white text-[10px] font-bold flex items-center gap-1 transition-colors"
        >
          {connecting ? <Loader2 size={11} className="animate-spin" /> : <LogIn size={11} />}
          {signedIn ? 'تحديث جلسة Puter' : 'تسجيل الدخول عبر Puter'}
        </button>
      </div>

      {errMsg && <p className="text-[10px] text-red-600 dark:text-red-400">{errMsg}</p>}
    </div>
  );
};
