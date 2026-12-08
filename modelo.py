"""
Panel de mercado: régimen + volatilidad esperada.
Se ejecuta cada mañana en GitHub Actions y escribe docs/datos.json,
que la página docs/index.html muestra.
"""
import os, json, datetime as dt, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score

warnings.filterwarnings("ignore")
INICIO = "2010-01-01"
ACCIONES = ['AAPL','ADBE','ADI','ADP','AMAT','AMD','AMGN','AMZN','ASML','AVGO','BKNG','CDNS','COST','CRWD','CSCO',
            'CTAS','GILD','GOOGL','HON','INTC','INTU','ISRG','KLAC','LRCX','MAR','MDLZ','MELI','META','MRVL','MSFT',
            'MU','NFLX','NVDA','ON','ORLY','PANW','PEP','PYPL','QCOM','REGN','SBUX','SNPS','TSLA','TSM','TXN','VRTX']
INDICES = ['QQQ', 'SPY']
NOMBRES = {'AAPL':'Apple','ADBE':'Adobe','ADI':'Analog Devices','ADP':'ADP','AMAT':'Applied Materials','AMD':'AMD',
 'AMGN':'Amgen','AMZN':'Amazon','ASML':'ASML','AVGO':'Broadcom','BKNG':'Booking','CDNS':'Cadence','COST':'Costco',
 'CRWD':'CrowdStrike','CSCO':'Cisco','CTAS':'Cintas','GILD':'Gilead','GOOGL':'Alphabet','HON':'Honeywell','INTC':'Intel',
 'INTU':'Intuit','ISRG':'Intuitive Surgical','KLAC':'KLA','LRCX':'Lam Research','MAR':'Marriott','MDLZ':'Mondelez',
 'MELI':'MercadoLibre','META':'Meta','MRVL':'Marvell','MSFT':'Microsoft','MU':'Micron','NFLX':'Netflix','NVDA':'NVIDIA',
 'ON':'ON Semiconductor','ORLY':"O'Reilly",'PANW':'Palo Alto Networks','PEP':'PepsiCo','PYPL':'PayPal','QCOM':'Qualcomm',
 'REGN':'Regeneron','SBUX':'Starbucks','SNPS':'Synopsys','TSLA':'Tesla','TSM':'TSMC','TXN':'Texas Instruments',
 'VRTX':'Vertex','QQQ':'Nasdaq-100 (QQQ)','SPY':'S&P 500 (SPY)'}
SALIDA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs", "datos.json")


FERIADOS = {'2026-01-01','2026-01-19','2026-02-16','2026-04-03','2026-05-25','2026-06-19','2026-07-03','2026-09-07','2026-11-26','2026-12-25',
            '2027-01-01','2027-01-18','2027-02-15','2027-03-26','2027-05-31','2027-06-18','2027-07-05','2027-09-06','2027-11-25','2027-12-24'}


def proxima_sesion(d):
    d = pd.Timestamp(d) + pd.Timedelta(days=1)
    while d.weekday() >= 5 or str(d.date()) in FERIADOS: d += pd.Timedelta(days=1)
    return str(d.date())


def sesiones_entre(desde, hasta):
    """Sesiones bursátiles en (desde, hasta]."""
    n, d = 0, pd.Timestamp(desde)
    while d < pd.Timestamp(hasta):
        d = pd.Timestamp(proxima_sesion(d)); n += 1
    return n


def resultados(tickers, PX, ultimo):
    """Próxima fecha de resultados y cuánto se movió históricamente cada acción el día que reaccionó a ellos."""
    out = {}
    if os.environ.get("MOCK"):
        rng = np.random.default_rng(3)
        for i, t in enumerate(tickers[:6]):
            f = pd.Timestamp(proxima_sesion(ultimo)) + pd.Timedelta(days=int(i))
            out[t] = {'fecha': str(f.date()), 'momento': ['antes de la apertura', 'después del cierre'][i % 2],
                      'sesiones': sesiones_entre(ultimo, f) + (i % 2), 'mov_tipico': round(float(rng.uniform(3, 9)), 2),
                      'rango_tipico': round(float(rng.uniform(4, 11)), 2), 'n_reportes': 8}
        return out
    import yfinance as yf
    for t in tickers:
        try:
            ed = yf.Ticker(t).get_earnings_dates(limit=12)
            fechas = [] if ed is None else list(ed.index)
        except Exception:
            fechas = []
        px = PX[t]; movs, rngs, prox = [], [], None
        for f in fechas:
            f = pd.Timestamp(f)
            if f.tzinfo is not None: f = f.tz_convert('America/New_York')
            dia = pd.Timestamp(f.date()); antes = f.hour < 12
            if dia > ultimo or (dia == ultimo and not antes):
                if prox is None or f < prox: prox = f
                continue
            reac = px[px.index >= dia] if antes else px[px.index > dia]
            if len(reac) == 0: continue
            r_dia = reac.index[0]; ant = px[px.index < r_dia]
            if len(ant) == 0: continue
            movs.append(abs(reac['Close'].iloc[0] / ant['Close'].iloc[-1] - 1) * 100)
            rngs.append(np.log(reac['High'].iloc[0] / reac['Low'].iloc[0]) * 100)
        if prox is None:
            try:
                cal = yf.Ticker(t).calendar or {}
                fs = cal.get('Earnings Date') or []
                fs = [pd.Timestamp(x) for x in fs if pd.Timestamp(x) > ultimo]
                if fs: prox = min(fs)
            except Exception:
                pass
        reg = {'mov_tipico': round(float(np.median(movs[:8])), 2) if movs else None,
               'rango_tipico': round(float(np.median(rngs[:8])), 2) if rngs else None, 'n_reportes': len(movs[:8])}
        if prox is not None:
            dia = pd.Timestamp(prox.date()); hora = prox.hour if prox.tzinfo is not None or prox.hour else None
            despues = hora is not None and hora >= 12
            reg.update({'fecha': str(dia.date()),
                        'momento': '' if hora in (None, 0) else ('después del cierre' if despues else 'antes de la apertura'),
                        'sesiones': sesiones_entre(ultimo, dia) + (1 if despues else 0)})
        if movs or prox is not None: out[t] = reg
    return out


def leer_historial():
    try:
        with open(SALIDA) as f:
            return json.load(f).get('historial', []) or []
    except Exception:
        return []


def resumen_seguimiento(hist, n_ses=30):
    evaluados = [h for h in hist if h['real']][-n_ses:]
    filas = [(h['hecho'], h.get('sesion', ''), tk, v[0], v[1], v[2], h['real'][tk]) for h in evaluados for tk, v in h['pron'].items() if tk in h['real']]
    if not filas: return {'n': 0}
    tip = np.array([f[3] for f in filas]); alto = np.array([f[4] for f in filas]); real = np.array([f[6] for f in filas])
    peores = sorted(filas, key=lambda f: -f[6] / f[4])[:8]
    ult = evaluados[-1]
    ult_filas = sorted([(tk, v[0], v[1], v[2], ult['real'][tk]) for tk, v in ult['pron'].items() if tk in ult['real']], key=lambda x: -x[4] / x[2])
    return {'n': len(filas), 'sesiones': len(evaluados), 'desde': evaluados[0].get('sesion', evaluados[0]['hecho']), 'hasta': ult.get('sesion', ult['hecho']),
            'pct_bajo_tipico': round(float((real <= tip).mean() * 100), 1), 'pct_bajo_alto': round(float((real <= alto).mean() * 100), 1),
            'reconstruido': any(h.get('reconstruido') for h in evaluados),
            'peores': [{'sesion': f[1], 'ticker': f[2], 'nombre': NOMBRES.get(f[2], f[2]), 'tipico': f[3], 'alto': f[4], 'resultados': bool(f[5]), 'real': f[6]} for f in peores],
            'ultima': {'sesion': ult.get('sesion', ''), 'filas': [{'ticker': f[0], 'nombre': NOMBRES.get(f[0], f[0]), 'tipico': f[1], 'alto': f[2], 'resultados': bool(f[3]), 'real': f[4]} for f in ult_filas]}}


def descargar():
    import yfinance as yf
    tick = ACCIONES + INDICES + ['^VIX', '^VIX3M']
    raw = yf.download(tick, start=INICIO, auto_adjust=True, progress=False, group_by='ticker', threads=True)
    px = {}
    for t in tick:
        try:
            df = raw[t][['Open', 'High', 'Low', 'Close', 'Volume']].dropna(subset=['Close'])
            if len(df) > 300: px[t] = df
        except KeyError:
            pass
    return px


def datos_simulados():
    rng = np.random.default_rng(1); idx = pd.bdate_range('2010-01-04', dt.date.today() - dt.timedelta(days=1)); px = {}
    for t in ACCIONES + INDICES + ['^VIX', '^VIX3M']:
        n = len(idx); s = 0.012 * np.exp(np.cumsum(rng.normal(0, 0.03, n)) * 0.3)
        c = (20 if t.startswith('^') else 100) * np.exp(np.cumsum(rng.normal(0.0004, 1, n) * s))
        o = c * (1 + rng.normal(0, 0.004, n)); h = np.maximum(c, o) * (1 + abs(rng.normal(0, 1, n)) * s)
        l = np.minimum(c, o) * (1 - abs(rng.normal(0, 1, n)) * s)
        px[t] = pd.DataFrame({'Open': o, 'High': h, 'Low': l, 'Close': c, 'Volume': rng.integers(1e6, 5e6, n).astype(float)}, index=idx)
    return px


def main():
    PX = datos_simulados() if os.environ.get("MOCK") else descargar()
    QQ = PX['QQQ']; IDX = QQ.index; q_ret = QQ['Close'].pct_change()
    vix = PX['^VIX']['Close'].reindex(IDX).ffill()
    vix3m = PX['^VIX3M']['Close'].reindex(IDX).ffill() if '^VIX3M' in PX else vix

    # ---------- mercado y régimen ----------
    M = pd.DataFrame(index=IDX)
    M['vix'] = vix; M['vix_estructura'] = vix / vix3m
    M['nasdaq_vs_media200'] = QQ['Close'] / QQ['Close'].rolling(200).mean() - 1
    M['nasdaq_vol_20d'] = q_ret.rolling(20).std() * np.sqrt(252)
    cierres = pd.DataFrame({t: PX[t]['Close'].reindex(IDX) for t in ACCIONES if t in PX})
    M['amplitud'] = (cierres > cierres.rolling(50).mean()).where(cierres.notna()).mean(axis=1)
    M['nasdaq_rango_hoy'] = np.log(QQ['High'] / QQ['Low'])

    pm = lambda s: s.rolling(252, min_periods=120).rank(pct=True)
    E = pd.DataFrame(index=IDX)
    E['vix_pct'] = pm(M['vix']); E['vol_pct'] = pm(M['nasdaq_vol_20d'])
    E['estructura'] = ((M['vix_estructura'] - 0.80) / 0.30).clip(0, 1)
    E['amplitud_baja'] = 1 - M['amplitud']
    E['bajo_media200'] = (-M['nasdaq_vs_media200'] / 0.15).clip(0, 1)
    ESTRES = E.mean(axis=1, skipna=False).dropna()
    u50 = ESTRES.expanding(min_periods=500).quantile(0.50).shift(1)
    u90 = ESTRES.expanding(min_periods=500).quantile(0.90).shift(1)
    REG = pd.Series(np.where(ESTRES > u90, 'Pánico', np.where(ESTRES > u50, 'Tensión', 'Calma')), ESTRES.index)[u90.notna()]

    q5 = QQ['Open'].shift(-6) / QQ['Open'].shift(-1) - 1
    qr = np.log(QQ['High'] / QQ['Low']).shift(-1)
    t = pd.DataFrame({'reg': REG, 'q5': q5, 'rng': qr}).dropna(); t = t[t.index >= '2019-01-01']
    tabla_reg = []
    for r in ['Calma', 'Tensión', 'Pánico']:
        g = t[t.reg == r]
        if len(g) == 0: continue
        tabla_reg.append({'regimen': r, 'pct_dias': len(g) / len(t) * 100, 'qqq_5d_prom': g.q5.mean() * 100,
                          'semanas_positivas': (g.q5 > 0).mean() * 100, 'peor_5pct': g.q5.quantile(0.05) * 100,
                          'mejor_5pct': g.q5.quantile(0.95) * 100, 'rango_diario': g.rng.mean() * 100})

    # ---------- volatilidad ----------
    filas = []
    for tk in ACCIONES + INDICES:
        if tk not in PX: continue
        df = PX[tk].reindex(IDX); o, h, l, c = df['Open'], df['High'], df['Low'], df['Close']
        rg = np.log(h / l); r = c.pct_change(); f = pd.DataFrame(index=IDX)
        f['l_rango_hoy'] = np.log(rg.clip(lower=1e-4)); f['l_rango_5d'] = np.log(rg.rolling(5).mean().clip(lower=1e-4))
        f['l_rango_22d'] = np.log(rg.rolling(22).mean().clip(lower=1e-4))
        f['gap_abs'] = (o / c.shift() - 1).abs(); f['ret_1d'] = r
        f['beta'] = r.rolling(120).cov(q_ret) / q_ret.rolling(120).var()
        f['volumen_relativo'] = df['Volume'] / df['Volume'].rolling(20).mean()
        f['rango_hoy'] = rg; f['y'] = np.log(rg.shift(-1).clip(lower=1e-4)); f['ticker'] = tk
        filas.append(f)
    V = pd.concat(filas).join(M, how='left').replace([np.inf, -np.inf], np.nan)
    V['dia_semana'] = V.index.dayofweek
    V = V[(V.index >= '2012-01-01') & V['l_rango_22d'].notna()]
    HAR = ['l_rango_hoy', 'l_rango_5d', 'l_rango_22d']
    EXT = HAR + ['gap_abs', 'ret_1d', 'vix', 'vix_estructura', 'nasdaq_vol_20d', 'nasdaq_rango_hoy', 'amplitud', 'beta', 'volumen_relativo', 'dia_semana']
    L = V.dropna(subset=HAR + ['y'])
    gb = lambda: HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, max_iter=300, min_samples_leaf=200, random_state=0)

    # validación: últimos 2 años completos + año en curso (fuera de muestra)
    ult = L.index.max().year; val = []; resid = {'har': {}, 'gb': {}}; m_ult = None
    for a in [ult - 2, ult - 1, ult]:
        tr = L[L.index < pd.Timestamp(f'{a}-01-01') - pd.Timedelta(days=10)]; te = L[L.index.year == a]
        if len(te) < 500: continue
        m1 = LinearRegression().fit(tr[HAR], tr['y']); m2 = gb().fit(tr[EXT], tr['y'])
        p1, p2 = m1.predict(te[HAR]), m2.predict(te[EXT])
        resid['har'][a] = te['y'].values - p1; resid['gb'][a] = te['y'].values - p2
        val.append({'anio': a, 'r2_har': r2_score(te['y'], p1), 'r2_modelo': r2_score(te['y'], p2)})
        if a == ult: m_ult = (m1, m2, te)
    usar_gb = np.mean([v['r2_modelo'] for v in val]) > np.mean([v['r2_har'] for v in val]) + 0.005 if val else True
    modelo = gb().fit(L[EXT], L['y']) if usar_gb else LinearRegression().fit(L[HAR], L['y'])
    # "rango alto": el 90% de los días el rango real quedó por debajo (medido en años anteriores al actual)
    rs = resid['gb' if usar_gb else 'har']; prev_anios = [k for k in rs if k < ult] or list(rs)
    MULT_ALTO = float(np.exp(np.quantile(np.concatenate([rs[k] for k in prev_anios]), 0.90))) if rs else 1.8

    ultimo = V.index.max(); hoy = V[V.index == ultimo].set_index('ticker')
    pred = np.exp(modelo.predict(hoy[EXT] if usar_gb else hoy[HAR])) * 100
    normal = V[V.index > ultimo - pd.Timedelta(days=365)].groupby('ticker')['rango_hoy'].median() * 100
    prox = proxima_sesion(ultimo)
    RES = resultados([t for t in ACCIONES if t in PX], PX, ultimo)
    vol = []
    for i, tk in enumerate(hoy.index):
        precio = float(PX[tk]['Close'].iloc[-1]); prev = float(PX[tk]['Close'].iloc[-2])
        tip = float(pred[i]); alto = tip * MULT_ALTO; r = RES.get(tk)
        if r and r.get('sesiones') == 1 and r.get('mov_tipico'):
            alto = max(alto, r['rango_tipico'] or 0, r['mov_tipico'] * 1.5)
        vol.append({'ticker': tk, 'nombre': NOMBRES.get(tk, tk), 'precio': round(precio, 2), 'var_dia': round((precio / prev - 1) * 100, 2),
                    'rango_esperado': round(tip, 3), 'rango_alto': round(alto, 3), 'rango_normal': round(float(normal.get(tk, np.nan)), 3),
                    'vs_normal': round(float(tip / normal.get(tk, np.nan)), 2), 'indice': tk in INDICES, 'resultados': r})

    # ---------- seguimiento: pronóstico de ayer vs. lo que pasó ----------
    hist = leer_historial()
    def rango_real(tk, hecho):
        px = PX.get(tk)
        if px is None: return None
        fut = px[px.index > pd.Timestamp(hecho)]
        if len(fut) == 0: return None
        f = fut.iloc[0]; return round(float(np.log(f['High'] / f['Low']) * 100), 3), str(fut.index[0].date())
    if not hist and m_ult is not None:          # primera vez: reconstruye 30 sesiones fuera de muestra
        m1, m2, te = m_ult; mm = m2 if usar_gb else m1
        for d in sorted(te.index.unique())[-30:]:
            g = te[te.index == d]; p = np.exp(mm.predict(g[EXT] if usar_gb else g[HAR])) * 100
            hist.append({'hecho': str(d.date()), 'reconstruido': True,
                         'pron': {tk: [round(float(v), 3), round(float(v * MULT_ALTO), 3), 0] for tk, v in zip(g['ticker'], p)}, 'real': {}})
    hist = [h for h in hist if h['hecho'] != str(ultimo.date())]
    hist.append({'hecho': str(ultimo.date()), 'para': prox,
                 'pron': {v['ticker']: [v['rango_esperado'], v['rango_alto'], 1 if (v['resultados'] or {}).get('sesiones') == 1 else 0] for v in vol}, 'real': {}})
    for h in hist:
        for tk in h['pron']:
            if tk not in h['real']:
                rr = rango_real(tk, h['hecho'])
                if rr: h['real'][tk] = rr[0]; h['sesion'] = rr[1]
    corte = str((ultimo - pd.Timedelta(days=150)).date()); hist = [h for h in hist if h['hecho'] >= corte]
    seguimiento = resumen_seguimiento(hist)
    # ---------- historia para el gráfico (2 años) ----------
    hz = ESTRES[ESTRES.index >= ultimo - pd.Timedelta(days=730)]
    historia = [{'f': d.strftime('%Y-%m-%d'), 'e': round(float(v), 3), 'r': REG.get(d, ''),
                 'q': round(float(QQ['Close'].get(d, np.nan)), 2), 'u50': round(float(u50.get(d, np.nan)), 3), 'u90': round(float(u90.get(d, np.nan)), 3)}
                for d, v in hz.items()]

    out = {
        'fecha_datos': str(ESTRES.index[-1].date()),
        'generado_utc': dt.datetime.utcnow().strftime('%Y-%m-%d %H:%M'),
        'simulado': bool(os.environ.get("MOCK")),
        'regimen': REG.iloc[-1], 'estres': round(float(ESTRES.iloc[-1]), 3),
        'umbral_tension': round(float(u50.iloc[-1]), 3), 'umbral_panico': round(float(u90.iloc[-1]), 3),
        'componentes': {k: round(float(v), 3) for k, v in E.iloc[-1].items()},
        'mercado': {'vix': round(float(M['vix'].iloc[-1]), 2), 'vix_estructura': round(float(M['vix_estructura'].iloc[-1]), 3),
                    'amplitud': round(float(M['amplitud'].iloc[-1]) * 100, 1), 'nasdaq_vs_media200': round(float(M['nasdaq_vs_media200'].iloc[-1]) * 100, 2)},
        'tabla_regimen': [{k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()} for r in tabla_reg],
        'validacion_vol': [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()} for r in val],
        'modelo_vol': 'boosting' if usar_gb else 'HAR',
        'volatilidad': sorted(vol, key=lambda x: -x['rango_esperado']),
        'proxima_sesion': prox, 'mult_alto': round(MULT_ALTO, 3),
        'resultados_proximos': sorted([dict(ticker=k, nombre=NOMBRES.get(k, k), **v) for k, v in RES.items() if v.get('sesiones') is not None and 1 <= v['sesiones'] <= 5], key=lambda x: (x['sesiones'], x['ticker'])),
        'seguimiento': seguimiento, 'historial': hist,
        'historia': historia,
    }
    os.makedirs(os.path.dirname(SALIDA), exist_ok=True)
    with open(SALIDA, 'w') as f:
        f.write(json.dumps(out, ensure_ascii=False).replace('NaN', 'null'))
    print('Seguimiento:', {k: v for k, v in seguimiento.items() if k in ('n', 'pct_bajo_tipico', 'pct_bajo_alto')})
    print('Listo:', out['fecha_datos'], out['regimen'], f"estrés {out['estres']}", '· modelo vol:', out['modelo_vol'])


if __name__ == '__main__':
    main()
