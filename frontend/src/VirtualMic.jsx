import { useCallback, useEffect, useState } from "react";

// 场景四：虚拟麦克风。
// 真实能力：列端点、起停一个 vmic 子进程、看日志尾部。
// 不做：安装虚拟声卡、改系统默认设备；没装 VB-CABLE 时只给指引，不假造设备。
export default function VirtualMic({ onGotoLive }) {
  const [eps, setEps] = useState(null);
  const [st, setSt] = useState(null);
  const [regs, setRegs] = useState([]);
  const [regId, setRegId] = useState("");
  const [inDev, setInDev] = useState("");
  const [outDev, setOutDev] = useState("");
  const [pd, setPd] = useState("on");
  const [cableLike, setCableLike] = useState(null);
  const [err, setErr] = useState("");
  const [busy, setBusy] = useState(false);

  const loadEps = useCallback(async () => {
    try {
      const e = await (await fetch("/api/vmic/endpoints")).json();
      setEps(e);
      if (e.ok) {
        const outs = e.outputs || [];
        // 优先选真正的虚拟声卡驱动（CABLE/VoiceMeeter）；Steam Streaming 一类
        // 虽然名字里带 "streaming"，但通常不会出现在别的软件的麦克风列表里
        const rank = (n) => (/cable|voicemeeter|virtual audio/i.test(n) ? 0 : 1);
        const virt = outs.filter((d) => d.virtual).sort((a, b) => rank(a.name) - rank(b.name));
        setOutDev((cur) => cur || virt[0]?.name || outs[0]?.name || "");
        setCableLike(virt.some((d) => rank(d.name) === 0));
        const ins = e.inputs || [];
        const mic = ins.find((d) => !d.virtual && /wasapi/i.test(d.hostapi)) || ins[0];
        setInDev((cur) => cur || mic?.name || "");
      }
    } catch {
      setEps({ ok: false, error: "无法连接后端服务" });
    }
  }, []);

  const loadStatus = useCallback(async () => {
    try {
      setSt(await (await fetch("/api/vmic/status")).json());
    } catch {
      setSt({ running: false, log_tail: "无法连接后端服务" });
    }
  }, []);

  useEffect(() => {
    void loadEps();
    void loadStatus();
    fetch("/api/registrations")
      .then((r) => r.json())
      .then((d) => {
        const list = d.registrations || [];
        setRegs(list);
        if (list[0]) setRegId(list[0].id);
      })
      .catch(() => {});
  }, [loadEps, loadStatus]);

  useEffect(() => {
    if (!st?.running) return;
    const t = setInterval(() => void loadStatus(), 2000);
    return () => clearInterval(t);
  }, [st?.running, loadStatus]);

  const start = async () => {
    setErr("");
    if (!regId) {
      setErr("还没有声纹档案。先到「实时提取」录 3–5 秒或上传一段音频注册。");
      return;
    }
    setBusy(true);
    try {
      const q = new URLSearchParams({ profile: regId, input: inDev, output: outDev, post_denoise: pd });
      const r = await fetch(`/api/vmic/start?${q}`, { method: "POST" });
      const d = await r.json();
      setSt(d.status || d);
      if (!r.ok) setErr(d.error || `启动失败（HTTP ${r.status}）`);
    } catch (e) {
      setErr(`启动失败：${e.message || e}`);
    } finally {
      setBusy(false);
    }
  };

  const stop = async () => {
    setBusy(true);
    try {
      const d = await (await fetch("/api/vmic/stop", { method: "POST" })).json();
      setSt(d.status || null);
    } catch (e) {
      setErr(`停止失败：${e.message || e}`);
    } finally {
      setBusy(false);
    }
  };

  const virtOuts = (eps?.outputs || []).filter((d) => d.virtual);
  const logLines = (st?.log_tail || "").trim().split("\n").slice(-12);

  return (
    <div className="s1">
      <header className="s1-head">
        <h1>虚拟麦克风</h1>
        <p>
          把提纯后的声音送进系统虚拟声卡，让 Zoom / 腾讯会议 / 录屏软件直接把它当麦克风。
          这里只负责「起停 + 状态 + 日志」；虚拟声卡本身需要在系统里安装，本页不会替你装。
        </p>
      </header>

      <div className="s1-card">
        <h3 className="s1-h3">① 端点状态</h3>
        {!eps && <p className="s1-meta">正在枚举音频端点…</p>}
        {eps && !eps.ok && (
          <div className="s1-err">
            枚举端点失败：{eps.error}
            <div className="s1-meta" style={{ marginTop: 6 }}>
              常见原因：PortAudio 未就绪、音频服务被独占、或当前是远程桌面会话。此时无法启动，
              可先用「实时提取」验证模型链路。
            </div>
          </div>
        )}
        {eps && eps.ok && (
          <>
            <div className="s1-kv">
              <span>输入端点</span>
              <b>{(eps.inputs || []).length} 个</b>
              <span>输出端点</span>
              <b>{(eps.outputs || []).length} 个</b>
              <span>虚拟声卡</span>
              <b>{virtOuts.length ? `${virtOuts.length} 个（${virtOuts.map((d) => d.name).join(" / ")}）` : "未检测到"}</b>
            </div>
            {!virtOuts.length && (
              <div className="s1-warn">
                未检测到虚拟声卡。需要先安装 VB-CABLE（或 VoiceMeeter / Virtual Audio Cable），
                安装后重启音频服务并点「刷新端点」。安装前本页的「启动」会输出到普通扬声器，
                别的软件无法把它当麦克风。
              </div>
            )}
            {virtOuts.length > 0 && cableLike === false && (
              <div className="s1-warn">
                检测到的虚拟端点只有 Steam Streaming 一类（如「Steam Streaming Speakers」）。
                它们通常不会出现在 Zoom / 腾讯会议的麦克风列表里，不能当作虚拟麦克风使用。
                要真正让其他软件选到，需安装 VB-CABLE，然后刷新端点。
              </div>
            )}
            <div className="s1-row">
              <button className="s1-btn ghost" onClick={() => void loadEps()} disabled={busy}>
                刷新端点
              </button>
            </div>
          </>
        )}

        <hr className="s1-sep" />

        <h3 className="s1-h3">② 声纹与路由</h3>
        <div className="s1-row" style={{ flexWrap: "wrap" }}>
          <label className="s1-field">
            <span>声纹档案</span>
            <select value={regId} onChange={(e) => setRegId(e.target.value)} disabled={busy || st?.running}>
              {!regs.length && <option value="">（还没有档案）</option>}
              {regs.map((r) => (
                <option key={r.id} value={r.id}>
                  {r.id} · {r.seconds}s · {r.source || "?"}
                </option>
              ))}
            </select>
          </label>
          <label className="s1-field">
            <span>采集（真实麦克风）</span>
            <select value={inDev} onChange={(e) => setInDev(e.target.value)} disabled={busy || st?.running}>
              {(eps?.inputs || []).map((d) => (
                <option key={d.index} value={d.name}>
                  {d.name}（{d.hostapi}, {d.sr}Hz）
                </option>
              ))}
            </select>
          </label>
          <label className="s1-field">
            <span>输出（虚拟声卡 Input）</span>
            <select value={outDev} onChange={(e) => setOutDev(e.target.value)} disabled={busy || st?.running}>
              {(eps?.outputs || []).map((d) => (
                <option key={d.index} value={d.name}>
                  {d.virtual ? "★ " : ""}
                  {d.name}（{d.hostapi}, {d.sr}Hz）
                </option>
              ))}
            </select>
          </label>
        </div>
        <div className="s1-row">
          <button className="s1-btn ghost" onClick={onGotoLive} disabled={busy || st?.running}>
            去注册声纹
          </button>
          <label className="s1-field" style={{ maxWidth: 220 }}>
            <span>后置降噪</span>
            <select value={pd} onChange={(e) => setPd(e.target.value)} disabled={busy || st?.running}>
              <option value="on">开（-18dB 谱减，语音场景）</option>
              <option value="off">关（音乐/已降噪）</option>
            </select>
          </label>
        </div>

        <hr className="s1-sep" />

        <h3 className="s1-h3">③ 启动与停止</h3>
        <div className="s1-kv">
          <span>运行状态</span>
          <b>{st?.running ? `运行中 · PID ${st.pid} · ${st.elapsed_s}s` : "未运行"}</b>
          <span>档案</span>
          <b>{st?.profile || "–"}</b>
          <span>输出端点</span>
          <b>{st?.output || "–"}</b>
        </div>
        <div className="s1-row">
          <button className="s1-btn" onClick={start} disabled={busy || st?.running || !eps?.ok}>
            启动虚拟麦克风
          </button>
          <button className="s1-btn ghost" onClick={stop} disabled={busy || !st?.running}>
            停止
          </button>
        </div>
        {err && <div className="s1-err">{err}</div>}

        {logLines.length > 0 && (
          <>
            <div className="s1-meta" style={{ marginTop: 12 }}>进程日志（末 12 行）</div>
            <pre className="s1-log">{logLines.join("\n")}</pre>
          </>
        )}

        <p className="s1-note">
          失败兜底：① 日志出现「没有可用的音频端点」→ 检查虚拟声卡是否装好、是否被其他程序独占；
          ② 出现「找不到声纹档案」→ 回到「实时提取」重新注册；③ 出现「权重缺失」→ 确认
          app/models/x16_stream 下的 onnx 文件存在。启动后 2 秒内进程退出，本页会把退出码与日志一起显示。
          <br />
          已知边界：输出到非虚拟端点时会从扬声器外放（可能被麦克风二次采集形成回授）；同一虚拟声卡同一时刻只建议一个程序读取。
        </p>
      </div>
    </div>
  );
}
