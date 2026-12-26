import{at as e,it as t,n,yt as r}from"./chunks/framework.YUSe1rls.js";var i=JSON.parse(`{"title":"JAX submodels","description":"","frontmatter":{},"headers":[],"relativePath":"jax-submodels.md","filePath":"jax-submodels.md","lastUpdated":0}`),a=n({name:`jax-submodels.md`},[[`render`,function(n,i,a,o,s,c){return r(),t(`div`,null,[...i[0]||=[e(`<h1 id="JAX-submodels" tabindex="-1">JAX submodels <a class="header-anchor" href="#JAX-submodels" aria-label="Permalink to “JAX submodels”">​</a></h1><p>This guide continues <a href="https://nsiccha.github.io/ReactiveKernels.jl/dev/jax" target="_blank" rel="noreferrer">JAX source</a> on ReactiveKernels&#39; site: how the JAX module of an <code>@rkppl</code> model shares the functions of its submodels.</p><h2 id="Named-submodels-and-shared-entries" tabindex="-1">Named submodels and shared entries <a class="header-anchor" href="#Named-submodels-and-shared-entries" aria-label="Permalink to “Named submodels and shared entries”">​</a></h2><p>Repeated calls to an authored submodel share a Python function when their selected computations agree. A scoped rewrite that changes the computation gets a separate function. Each function carries the submodel&#39;s documentation. The native model retains its expanded graph, so individual locals remain queryable.</p><p>The public density functions and <code>constrain</code> call a shared model function. Their output selectors are fixed by the wrappers, allowing JAX to trace only the requested computation. Call them as before: <code>log_density(u, **prepared)</code>. The submodel functions likewise take a static <code>outputs</code> selection; their arguments and array lengths remain runtime inputs. Consecutive statements that the same outputs need share one selection block (<code>if _entry in (...):</code>, or <code>if any(name in outputs for name in (...)):</code> in a submodel function), and the checks every public function runs, such as the packed-length check, run once before the per-function returns.</p><p>A plate may use separate functions for a scalar return value and a batched density. Combined computations, such as grouped scalar priors, retain their shared graph boundary. Interleaved dependencies split a submodel into named portions that execute in the original dependency order.</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">using</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> ReactiveKernels, ReactiveKernelsPPL</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">using</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> ReactiveKernelsJAX</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">@rkppl</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;"> effect</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(loc, scale, spread_rate, n) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF;">    &quot;Mean of the effect.&quot;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    mean </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">~</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> Normal</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(loc, scale)</span></span>
<span class="line"><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF;">    &quot;Spread of the members around the mean.&quot;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    spread </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">~</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> Exponential</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(spread_rate)</span></span>
<span class="line"><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF;">    &quot;Standardised member deviations.&quot;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    z[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">1</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">:</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">n] </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.~</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> Normal</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">.(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    return</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> mean </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> spread </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.*</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> z</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">end</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">model </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> @rkppl</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    a </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">~</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> effect</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(a_loc, a_scale, a_rate, n)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    b </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">~</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> effect</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(b_loc, b_scale, b_rate, n)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    y </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.~</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> Normal</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">.(a </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> b, noise)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">end</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">bound </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> model</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(; n </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, a_loc </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 0.0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, a_scale </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 1.0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, a_rate </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 1.0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">               b_loc </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 0.0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, b_scale </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 1.0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, b_rate </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 1.0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, noise </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 1.0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">|</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        (; y </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">0.1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">0.2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">0.3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">])</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">built </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> build_kernel</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(bound)</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">print</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">jax_source</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(built, bound))</span></span></code></pre></div><div class="language-" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang"></span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">&quot;&quot;&quot;Generated by ReactiveKernelsPPL.jax_source from a built @rkppl program; do not edit.</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">Data: a_loc, a_rate, a_scale, b_loc, b_rate, b_scale, n, noise, y.</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">Model documentation:</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">- \`a.mean\`: Mean of the effect.</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">- \`a.spread\`: Spread of the members around the mean.</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">- \`a.z\`: Standardised member deviations.</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">- \`b.mean\`: Mean of the effect.</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">- \`b.spread\`: Spread of the members around the mean.</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">- \`b.z\`: Standardised member deviations.</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">&quot;&quot;&quot;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">import collections.abc</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">import numpy as np</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">import scipy.special as ssp</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">from typing import Any</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">import jax</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">import jax.numpy as jnp</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">import jax.scipy.linalg</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">import jax.scipy.special as jsp</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">from jax.typing import ArrayLike</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">jax.config.update(&quot;jax_enable_x64&quot;, True)</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">DATA = {&quot;a_loc&quot;: {&quot;dtype&quot;: &quot;float64&quot;, &quot;ndim&quot;: 0, &quot;ragged&quot;: False}, &quot;a_rate&quot;: {&quot;dtype&quot;: &quot;float64&quot;, &quot;ndim&quot;: 0, &quot;ragged&quot;: False}, &quot;a_scale&quot;: {&quot;dtype&quot;: &quot;float64&quot;, &quot;ndim&quot;: 0, &quot;ragged&quot;: False}, &quot;b_loc&quot;: {&quot;dtype&quot;: &quot;float64&quot;, &quot;ndim&quot;: 0, &quot;ragged&quot;: False}, &quot;b_rate&quot;: {&quot;dtype&quot;: &quot;float64&quot;, &quot;ndim&quot;: 0, &quot;ragged&quot;: False}, &quot;b_scale&quot;: {&quot;dtype&quot;: &quot;float64&quot;, &quot;ndim&quot;: 0, &quot;ragged&quot;: False}, &quot;n&quot;: {&quot;dtype&quot;: &quot;int64&quot;, &quot;ndim&quot;: 0, &quot;ragged&quot;: False}, &quot;noise&quot;: {&quot;dtype&quot;: &quot;float64&quot;, &quot;ndim&quot;: 0, &quot;ragged&quot;: False}, &quot;y&quot;: {&quot;dtype&quot;: &quot;float64&quot;, &quot;ndim&quot;: 1, &quot;ragged&quot;: False}}</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">INPUTS = (&quot;unconstrained&quot;, &quot;ppl_last_a_z&quot;, &quot;ppl_first_b_z&quot;, &quot;ppl_last_b_z&quot;, &quot;y&quot;, &quot;noise&quot;, &quot;_ppl_pw_y_resp_lanes_1&quot;, &quot;_ppl_pw_y_resp_lanes_2&quot;, &quot;_ppl_pw_y_resp_lane_order&quot;, &quot;location_binding&quot;, &quot;scale_binding&quot;, &quot;ppl_prior_a_mean_log_scale&quot;, &quot;ppl_prior_a_spread_log_scale&quot;, &quot;scale_binding_2&quot;, &quot;location_binding_2&quot;, &quot;scale_binding_3&quot;, &quot;ppl_prior_b_mean_log_scale&quot;, &quot;ppl_prior_b_spread_log_scale&quot;, &quot;scale_binding_4&quot;, &quot;n&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">PREPARED = {&quot;ppl_last_a_z&quot;: {&quot;dtype&quot;: &quot;int64&quot;, &quot;ndim&quot;: 0, &quot;ragged&quot;: False}, &quot;ppl_first_b_z&quot;: {&quot;dtype&quot;: &quot;int64&quot;, &quot;ndim&quot;: 0, &quot;ragged&quot;: False}, &quot;ppl_last_b_z&quot;: {&quot;dtype&quot;: &quot;int64&quot;, &quot;ndim&quot;: 0, &quot;ragged&quot;: False}, &quot;y&quot;: {&quot;dtype&quot;: &quot;float64&quot;, &quot;ndim&quot;: 1, &quot;ragged&quot;: False}, &quot;noise&quot;: {&quot;dtype&quot;: &quot;float64&quot;, &quot;ndim&quot;: 0, &quot;ragged&quot;: False}, &quot;_ppl_pw_y_resp_lanes_1&quot;: {&quot;dtype&quot;: &quot;int64&quot;, &quot;ndim&quot;: 1, &quot;ragged&quot;: False}, &quot;_ppl_pw_y_resp_lanes_2&quot;: {&quot;dtype&quot;: &quot;int64&quot;, &quot;ndim&quot;: 1, &quot;ragged&quot;: False}, &quot;_ppl_pw_y_resp_lane_order&quot;: {&quot;dtype&quot;: &quot;int64&quot;, &quot;ndim&quot;: 1, &quot;ragged&quot;: False}, &quot;location_binding&quot;: {&quot;dtype&quot;: &quot;float64&quot;, &quot;ndim&quot;: 0, &quot;ragged&quot;: False}, &quot;scale_binding&quot;: {&quot;dtype&quot;: &quot;float64&quot;, &quot;ndim&quot;: 0, &quot;ragged&quot;: False}, &quot;ppl_prior_a_mean_log_scale&quot;: {&quot;dtype&quot;: &quot;float64&quot;, &quot;ndim&quot;: 0, &quot;ragged&quot;: False}, &quot;ppl_prior_a_spread_log_scale&quot;: {&quot;dtype&quot;: &quot;float64&quot;, &quot;ndim&quot;: 0, &quot;ragged&quot;: False}, &quot;scale_binding_2&quot;: {&quot;dtype&quot;: &quot;float64&quot;, &quot;ndim&quot;: 0, &quot;ragged&quot;: False}, &quot;location_binding_2&quot;: {&quot;dtype&quot;: &quot;float64&quot;, &quot;ndim&quot;: 0, &quot;ragged&quot;: False}, &quot;scale_binding_3&quot;: {&quot;dtype&quot;: &quot;float64&quot;, &quot;ndim&quot;: 0, &quot;ragged&quot;: False}, &quot;ppl_prior_b_mean_log_scale&quot;: {&quot;dtype&quot;: &quot;float64&quot;, &quot;ndim&quot;: 0, &quot;ragged&quot;: False}, &quot;ppl_prior_b_spread_log_scale&quot;: {&quot;dtype&quot;: &quot;float64&quot;, &quot;ndim&quot;: 0, &quot;ragged&quot;: False}, &quot;scale_binding_4&quot;: {&quot;dtype&quot;: &quot;float64&quot;, &quot;ndim&quot;: 0, &quot;ragged&quot;: False}, &quot;n&quot;: {&quot;dtype&quot;: &quot;int64&quot;, &quot;ndim&quot;: 0, &quot;ragged&quot;: False}}</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">UNTRANSLATED = {}</span></span>
<span class="line"></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">def _rk_integers(value, path, type_name, dtype):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    # Raw data declared as an array of the integer type or Bool \`type_name\`, at its dtype.</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    # Another width and whole floats are cast. A number the type does not hold raises:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    # NumPy&#39;s cast alone makes 1.5 a 1, and 300 a 44 in a UInt8.</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    raw = np.asarray(value)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if raw.dtype.kind not in &quot;biu&quot; and not hasattr(value, &quot;dtype&quot;):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        # A list with floats among its integers would round them all to float64.</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        raw = np.asarray(value, dtype=object)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if np.can_cast(raw.dtype, dtype, &quot;safe&quot;):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        return np.asarray(raw, dtype=dtype)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    low, high = _rk_integer_range(dtype)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if raw.dtype.kind in &quot;iuf&quot;:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        # A float holds the power of two \`high + 1\` exactly; \`high\` would round up to it.</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        with np.errstate(all=&quot;ignore&quot;):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            held = (raw &gt;= low) &amp; (raw &lt; high + 1)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            if raw.dtype.kind == &quot;f&quot;:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                held = held &amp; (raw == np.trunc(raw))</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    else:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        held = np.array([_rk_integer_holds(x, low, high) for x in raw.flat], dtype=bool).reshape(raw.shape)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if not np.all(held):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        at = tuple(np.argwhere(~held)[0])</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        _rk_integer_refused(raw[at], (*path, *at), type_name)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    return np.asarray(raw, dtype=dtype)</span></span>
<span class="line"></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">def _rk_integer(value, path, type_name, dtype):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    # One raw number, checked as \`_rk_integers\` checks an array. An integer stays the value</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    # it was given as. \`dtype\` is None for a type without one (BigInt): any whole number.</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    raw = value if hasattr(value, &quot;dtype&quot;) else np.asarray(value)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    kinds = &quot;b&quot; if dtype is np.bool_ else &quot;iu&quot;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if raw.ndim or raw.dtype.kind in kinds and (dtype is None or np.can_cast(raw.dtype, dtype, &quot;safe&quot;)):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        return value</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    x = raw.item()</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if not _rk_integer_holds(x, *_rk_integer_range(dtype)):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        _rk_integer_refused(x, path, type_name)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    return value if raw.dtype.kind in kinds else bool(x) if dtype is np.bool_ else int(x)</span></span>
<span class="line"></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">def _rk_integer_range(dtype):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if dtype is None:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        return -np.inf, np.inf</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    return (0, 1) if dtype is np.bool_ else (int(np.iinfo(dtype).min), int(np.iinfo(dtype).max))</span></span>
<span class="line"></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">def _rk_integer_holds(x, low, high):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    # Text is left to the cast, which reads an integer from it or raises. As a Bool, any</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    # text is true, also &quot;0&quot;.</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if isinstance(x, (str, bytes)):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        return high != 1</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    try:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        return bool(int(x) == x and low &lt;= x &lt;= high)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    except (OverflowError, TypeError, ValueError):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        return False</span></span>
<span class="line"></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">def _rk_integer_refused(x, path, type_name):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    name = &quot;&quot;.join(p if isinstance(p, str) else &quot;[%d]&quot; % p for p in path)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    raise ValueError(&quot;\`%s\` is %r, which %s does not hold&quot; % (</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        name, x.item() if isinstance(x, np.generic) else x, type_name))</span></span>
<span class="line"></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">import sys as _rk_sys</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">import types as _rk_types</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;"># Defined once per Python process, by the first module to run this block,</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;"># so that the values every module builds are one JAX pytree type.</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">_rk_shared = _rk_sys.modules.get(&quot;_reactivekernels_StaticInt_5af94b6b5f9ec279&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">if _rk_shared is None:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    class StaticInt(int):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        &quot;&quot;&quot;An integer of the prepared data that sets a shape or decides a branch.</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        It is an \`int\` everywhere, and \`jax.jit\` treats it as static, so the</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        functions jit with the prepared data as arguments; a new value traces</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        them again. \`declared_dtype\` is the dtype of the Bool or sized integer it</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        was prepared from, converted to that dtype as a prepared array is, or</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        None for the default integer.</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        &quot;&quot;&quot;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        def __new__(cls, value, dtype=None):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            if dtype is not None:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                dtype = np.dtype(dtype)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                value = np.asarray(value, dtype=dtype).item()</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            self = super().__new__(cls, value)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            self.declared_dtype = dtype</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            return self</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        def __repr__(self):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            if self.declared_dtype is None:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                return &quot;StaticInt(%d)&quot; % int(self)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            return &quot;StaticInt(%d, %r)&quot; % (int(self), self.declared_dtype.name)</span></span>
<span class="line"></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    jax.tree_util.register_pytree_node(StaticInt, lambda s: ((), (int(s), s.declared_dtype)),</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                                       lambda aux, _: StaticInt(*aux))</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    _rk_shared = _rk_types.ModuleType(&quot;_reactivekernels_StaticInt_5af94b6b5f9ec279&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    _rk_shared.__dict__.update(StaticInt=StaticInt)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    _rk_shared = _rk_sys.modules.setdefault(&quot;_reactivekernels_StaticInt_5af94b6b5f9ec279&quot;, _rk_shared)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">StaticInt = _rk_shared.StaticInt</span></span>
<span class="line"></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">def _rk_check(valid: ArrayLike, message: str) -&gt; None:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    # ReactiveKernels._runtime_check: raises when the program runs on values</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    # that fail the check. Tuples hold the checks of one run of code in their</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    # order, and the first that fails raises. None is a check that cannot fail.</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    several = isinstance(message, tuple)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if several:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        held = [(jnp.all(v), m) for v, m in zip(valid, message) if v is not None]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if not held:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            return</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        valid, message = jnp.stack([v for v, _ in held]), tuple(m for _, m in held)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    def check(v):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        import numpy as np</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if not np.all(v):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            raise ValueError(message[int(np.argmin(v))] if several else message)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    # A plate checks all active lanes together. Re-entering checked</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    # batches outer vmap axes too; an empty axis executes no checks.</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    @jax.custom_batching.custom_vmap</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    def checked(v):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        # Keep a successful check on the device, including inside scans.</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        jax.lax.cond(jnp.all(v), lambda: None, lambda: jax.debug.callback(check, v))</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        return ()</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    @checked.def_vmap</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    def checked_batch(axis_size, in_batched, v):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if axis_size:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            # The lanes&#39; flags are stored first. Without the barrier the GPU</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            # compiler puts what computes them into the reducing kernel.</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            checked(jnp.all(jax.lax.optimization_barrier(v), axis=0 if several else None))</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        return (), ()</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    # Indexed reads may batch this call: every lane shares its failure guard.</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    checked_batch._rk_checks_all_lanes = True</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    checked(valid)</span></span>
<span class="line"></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">def effect(</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    mean: ArrayLike,</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    ppl_prior_mean_location: ArrayLike,</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    ppl_prior_mean_log_scale: ArrayLike,</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    ppl_prior_mean_scale: ArrayLike,</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    ppl_prior_spread_log_scale: ArrayLike,</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    ppl_prior_spread_scale: ArrayLike,</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    spread: ArrayLike,</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    z: ArrayLike,</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    *,</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    outputs: tuple[str, ...],</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">) -&gt; dict:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    &quot;&quot;&quot;\`mean\`: Mean of the effect.</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    \`spread\`: Spread of the members around the mean.</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    \`z\`: Standardised member deviations.</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    &quot;&quot;&quot;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    results = {}</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if any(name in outputs for name in (&quot;value&quot;,)):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        def value_cell(mean_2, spread_2, z_2):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            plate_value = mean_2 + spread_2 * z_2</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            return plate_value</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        value = (jnp.zeros(z.shape[:1], dtype=jnp.float64) if 0 in z.shape[:1] else jax.vmap(value_cell, in_axes=(None, None, 0))(mean, spread, z))</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if any(name in outputs for name in (&quot;ppl_prior_mean&quot;, &quot;ppl_prior_mean_checked_call&quot;)):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        ppl_prior_mean_standardized = (mean - ppl_prior_mean_location) / jnp.where(jnp.logical_and(ppl_prior_mean_scale == 0, mean == ppl_prior_mean_location), 1.0, ppl_prior_mean_scale)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        ppl_prior_mean_logpdf_z = ppl_prior_mean_standardized</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        ppl_prior_mean_standard_logpdf = -0.5 * np.log(2 * np.pi) - 0.5 * (ppl_prior_mean_logpdf_z * ppl_prior_mean_logpdf_z)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        ppl_prior_mean_logpdf = ppl_prior_mean_standard_logpdf - jnp.where(jnp.logical_and(ppl_prior_mean_scale == 0, mean != ppl_prior_mean_location), 0.0, ppl_prior_mean_log_scale)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        ppl_prior_mean_checked_call = ppl_prior_mean_logpdf</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if any(name in outputs for name in (&quot;ppl_prior_mean&quot;,)):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        ppl_prior_mean = ppl_prior_mean_checked_call</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if any(name in outputs for name in (&quot;ppl_prior_spread&quot;, &quot;ppl_prior_spread_checked_call&quot;)):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        ppl_prior_spread_logpdf = jax.lax.cond(spread &lt; 0, lambda: -jnp.inf, lambda: -ppl_prior_spread_log_scale - spread / ppl_prior_spread_scale)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        ppl_prior_spread_checked_call = ppl_prior_spread_logpdf</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if any(name in outputs for name in (&quot;ppl_prior_spread&quot;,)):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        ppl_prior_spread = ppl_prior_spread_checked_call</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if any(name in outputs for name in (&quot;ppl_prior_z&quot;, &quot;ppl_pw_prior_z&quot;)):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        def ppl_pw_prior_z_cell(z_2):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            if not (jnp.asarray(0.0).ndim == 0 and (jnp.asarray(0.0).dtype == jnp.float64)):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                raise ValueError(&quot;authored argument requires Float64&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            if not (jnp.asarray(1.0).ndim == 0 and (jnp.asarray(1.0).dtype == jnp.float64)):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                raise ValueError(&quot;authored argument requires Float64&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            if not (jnp.asarray(z_2).ndim == 0 and (jnp.asarray(z_2).dtype == jnp.float64)):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                raise ValueError(&quot;authored argument requires Float64&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            log_scale = np.log(1.0)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            standardized_z = (z_2 - 0.0) / jnp.where((z_2 == 0.0 if 1.0 == 0 else False), 1.0, 1.0)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            logpdf_z = standardized_z</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            standard_logpdf = -0.5 * np.log(2 * np.pi) - 0.5 * (logpdf_z * logpdf_z)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            logpdf_log_density = standard_logpdf - jnp.where((z_2 != 0.0 if 1.0 == 0 else False), 0.0, log_scale)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            endpoint_value_checked_call = logpdf_log_density</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            endpoint_value = endpoint_value_checked_call</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            return endpoint_value</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        ppl_pw_prior_z = (jnp.zeros(z.shape[:1], dtype=jnp.float64) if 0 in z.shape[:1] else jax.vmap(ppl_pw_prior_z_cell, in_axes=(0,))(z))</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if any(name in outputs for name in (&quot;ppl_prior_z&quot;,)):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        ppl_prior_z = jnp.sum(ppl_pw_prior_z)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if &quot;ppl_prior_mean&quot; in outputs:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        results[&quot;ppl_prior_mean&quot;] = ppl_prior_mean</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if &quot;ppl_prior_spread&quot; in outputs:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        results[&quot;ppl_prior_spread&quot;] = ppl_prior_spread</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if &quot;ppl_prior_z&quot; in outputs:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        results[&quot;ppl_prior_z&quot;] = ppl_prior_z</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if &quot;ppl_pw_prior_z&quot; in outputs:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        results[&quot;ppl_pw_prior_z&quot;] = ppl_pw_prior_z</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if &quot;ppl_prior_mean_checked_call&quot; in outputs:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        results[&quot;ppl_prior_mean_checked_call&quot;] = ppl_prior_mean_checked_call</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if &quot;ppl_prior_spread_checked_call&quot; in outputs:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        results[&quot;ppl_prior_spread_checked_call&quot;] = ppl_prior_spread_checked_call</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if &quot;value&quot; in outputs:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        results[&quot;value&quot;] = value</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    return results</span></span>
<span class="line"></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">def _rk_broadcast_cell_axis(value: Any, shape: tuple) -&gt; Any:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    def widen(x):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        rank = len(shape)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        return x if x.shape[:rank] == shape else jnp.broadcast_to(x, shape + x.shape[rank:])</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    return jax.tree.map(widen, value)</span></span>
<span class="line"></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">class PreparedData(collections.abc.Mapping):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    &quot;&quot;&quot;The prepared data by name: what \`prepare_data\` and the layout functions return.</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    It reads like a dict (\`prepared[&quot;x&quot;]\`, \`.get\`, \`.items()\`, \`f(u, **prepared)\`)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    and \`dict(prepared)\` gives a plain dict of the same values. It cannot be</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    changed in place: build a new one with \`PreparedData({**prepared, name: value})\`.</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    As a JAX pytree its leaves are one flat array per dtype, which hold every</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    NumPy array and scalar, followed by any other value as its own leaf (a JAX</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    array keeps its device). A static value (an integer that sets a shape, a</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    string or an array of strings) is part of its structure, not a leaf, so a</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    new one traces a jitted function again. A Python number that \`PREPARED\` declares a scalar</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    is held at that dtype too: reading it gives the Python number, rounded to</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    the declared width, and inside a traced function it is a scalar of that</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    dtype rather than a weakly typed one. A number the declared dtype cannot</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    hold stays its own leaf. Passing it to a jitted function costs a few leaves</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    however many arrays it holds, and the function reads each value as a static</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    slice of its array. A value of two or more dimensions is read with the</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    row-major layout an argument has (\`with_layout_constraint\`): unpinned, the</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    reshape of a slice leaves its layout to XLA, whose choice under \`vmap\` over</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    many chains slowed the computations reading it (snag</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    \`packed-preparedd-20adb5a4\`). \`jax.device_put\` and \`jax.tree_util.tree_map\`</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    keep it packed.</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    &quot;&quot;&quot;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    __slots__ = (&quot;_buffers&quot;, &quot;_others&quot;, &quot;_layout&quot;, &quot;_index&quot;, &quot;_values&quot;)</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    def __init__(self, values=(), scalars=None, /, **named):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        values = dict(values, **named)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        names = tuple(values)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if scalars is None:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            scalars = globals().get(&quot;_RK_PREPARED_SCALARS&quot;, {})</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        pairs, tree = jax.tree_util.tree_flatten_with_path(values)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        groups, spec, others = {}, [], []</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        for path, leaf in pairs:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            python = None</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            if type(leaf) in (bool, int, float, complex) and len(path) == 1:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                packed = _rk_pack_number(leaf, scalars.get(getattr(path[0], &quot;key&quot;, None)))</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                if packed is not None:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                    leaf, python = packed, type(leaf)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            if isinstance(leaf, (np.ndarray, np.generic)) and leaf.dtype.kind in &quot;biufc&quot;:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                array = np.asarray(leaf)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                group = groups.setdefault(array.dtype, [])</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                offset = sum(part.size for part in group)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                group.append(array.reshape(-1))</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                spec.append((array.dtype, offset, array.shape, isinstance(leaf, np.generic), python))</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            else:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                spec.append(len(others))</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                others.append(leaf)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        dtypes = tuple(groups)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        buffers = []</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        for dtype in dtypes:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            buffer = np.concatenate(groups[dtype])</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            buffer.flags.writeable = False</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            buffers.append(buffer)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        self._buffers, self._others = tuple(buffers), tuple(others)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        self._layout = (names, tree, dtypes, tuple(spec))</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        self._index, self._values = None, {}</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    @classmethod</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    def _unflatten(cls, layout, children):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        self = object.__new__(cls)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        count = len(layout[2])</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        self._buffers, self._others = tuple(children[:count]), tuple(children[count:])</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        self._layout, self._index, self._values = layout, None, {}</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        return self</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    def _flatten(self):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        return (*self._buffers, *self._others), self._layout</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    def __reduce__(self):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        return PreparedData._unflatten, (self._layout, (*self._buffers, *self._others))</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    def __deepcopy__(self, memo):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        import copy</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        buffers = copy.deepcopy(self._buffers, memo)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        for buffer in buffers:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            if isinstance(buffer, np.ndarray):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                buffer.flags.writeable = False</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        return PreparedData._unflatten(self._layout, (*buffers, *copy.deepcopy(self._others, memo)))</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    def _read(self, entry):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if isinstance(entry, int):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            return self._others[entry]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        dtype, offset, shape, scalar, python = entry</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        buffer = self._buffers[self._layout[2].index(dtype)]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        size = int(np.prod(shape, dtype=np.int64))</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if isinstance(buffer, np.ndarray):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            if scalar:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                return buffer[offset] if python is None else python(buffer[offset])</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            return buffer[offset:offset + size].reshape(shape)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        value = jax.lax.slice_in_dim(buffer, offset, offset + size).reshape(shape)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if len(shape) &lt; 2:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            return value</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        from jax.experimental.layout import Layout, with_layout_constraint</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        return with_layout_constraint(value, Layout(major_to_minor=tuple(range(len(shape)))))</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    def __getitem__(self, name):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if name in self._values:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            return self._values[name]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        _, tree, _, spec = self._layout</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if self._index is None:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            self._index = jax.tree_util.tree_unflatten(tree, range(len(spec)))</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        value = jax.tree_util.tree_map(lambda leaf: self._read(spec[leaf]), self._index[name])</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        # A tracer belongs to the trace that made it, which may be one branch</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        # or loop body of the caller&#39;s, so only a value without one is kept.</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        # Each read builds its own name alone: \`**prepared\` reads every name.</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if not any(isinstance(leaf, jax.core.Tracer) for leaf in jax.tree_util.tree_leaves(value)):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            self._values[name] = value</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        return value</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    def __iter__(self):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        return iter(self._layout[0])</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    def __len__(self):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        return len(self._layout[0])</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    def __contains__(self, name):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        return name in self._layout[0]</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    def __repr__(self):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        return &quot;PreparedData(&quot; + &quot;, &quot;.join(self._layout[0]) + &quot;)&quot;</span></span>
<span class="line"></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">def _rk_pack_number(value: Any, dtype: Any) -&gt; Any:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    # The Python number \`value\` as a NumPy scalar of \`dtype\` (the dtype</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    # \`PREPARED\` declares for it), or None when no dtype is declared or the</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    # dtype cannot hold it: a float rounds to a narrower float, but an integer</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    # must survive exactly and a finite float may not overflow.</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if dtype is None:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        return None</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    try:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        with np.errstate(all=&quot;ignore&quot;):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            packed = np.asarray(value, dtype=dtype)[()]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    except (TypeError, ValueError, OverflowError):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        return None</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if packed.dtype.kind not in &quot;biufc&quot;:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        return None</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if isinstance(value, float) and packed.dtype.kind in &quot;fc&quot;:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        return packed if np.isfinite(packed) or not np.isfinite(value) else None</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    return packed if packed.item() == value else None</span></span>
<span class="line"></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">jax.tree_util.register_pytree_node(PreparedData, PreparedData._flatten, PreparedData._unflatten)</span></span>
<span class="line"></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">_RK_PREPARED_SCALARS = {&quot;ppl_last_a_z&quot;: &quot;int64&quot;, &quot;ppl_first_b_z&quot;: &quot;int64&quot;, &quot;ppl_last_b_z&quot;: &quot;int64&quot;, &quot;noise&quot;: &quot;float64&quot;, &quot;location_binding&quot;: &quot;float64&quot;, &quot;scale_binding&quot;: &quot;float64&quot;, &quot;ppl_prior_a_mean_log_scale&quot;: &quot;float64&quot;, &quot;ppl_prior_a_spread_log_scale&quot;: &quot;float64&quot;, &quot;scale_binding_2&quot;: &quot;float64&quot;, &quot;location_binding_2&quot;: &quot;float64&quot;, &quot;scale_binding_3&quot;: &quot;float64&quot;, &quot;ppl_prior_b_mean_log_scale&quot;: &quot;float64&quot;, &quot;ppl_prior_b_spread_log_scale&quot;: &quot;float64&quot;, &quot;scale_binding_4&quot;: &quot;float64&quot;, &quot;n&quot;: &quot;int64&quot;}</span></span>
<span class="line"></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">def prepare_data(a_loc: ArrayLike, a_rate: ArrayLike, a_scale: ArrayLike, b_loc: ArrayLike, b_rate: ArrayLike, b_scale: ArrayLike, n: ArrayLike, noise: ArrayLike, y: ArrayLike) -&gt; PreparedData:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    &quot;&quot;&quot;The functions&#39; data inputs, computed from the raw data once per dataset.</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    Pass the data by the names the model reads them; a list of arrays is a ragged</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    column. Call the other functions with the result: \`f(u, **prepared)\`.</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    &quot;&quot;&quot;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if np.ndim(a_loc) != 0: raise ValueError(&quot;authored argument requires Float64&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if np.ndim(a_rate) != 0: raise ValueError(&quot;authored argument requires Float64&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if np.ndim(a_scale) != 0: raise ValueError(&quot;authored argument requires Float64&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if np.ndim(b_loc) != 0: raise ValueError(&quot;authored argument requires Float64&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if np.ndim(b_rate) != 0: raise ValueError(&quot;authored argument requires Float64&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if np.ndim(b_scale) != 0: raise ValueError(&quot;authored argument requires Float64&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    n = _rk_integer(n, &quot;n&quot;, &quot;Int64&quot;, np.int64)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    y = np.asarray(y, dtype=np.float64)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    rkppl_value_a_loc = a_loc</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    rkppl_value_a_rate = a_rate</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    rkppl_value_a_scale = a_scale</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    rkppl_value_b_loc = b_loc</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    rkppl_value_b_rate = b_rate</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    rkppl_value_b_scale = b_scale</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    rkppl_value_n = n</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    rkppl_value_noise = noise</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    ppl_last_a_z = 4 + n</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    ppl_first_b_z = ppl_last_a_z + 1</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    ppl_last_b_z = ppl_first_b_z + (n - 1)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    location_binding = 1.0 * a_loc</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    scale_binding = 1.0 * a_scale</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if not np.all(np.all(np.logical_not(scale_binding &lt; 0))):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        raise ValueError(&quot;DomainError: log of a negative real value&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    ppl_prior_a_mean_log_scale = np.log(scale_binding)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    scale_binding_2 = 1.0 * a_rate</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if not np.all(np.all(np.logical_not(scale_binding_2 &lt; 0))):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        raise ValueError(&quot;DomainError: log of a negative real value&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    ppl_prior_a_spread_log_scale = np.log(scale_binding_2)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    location_binding_2 = 1.0 * b_loc</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    scale_binding_3 = 1.0 * b_scale</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if not np.all(np.all(np.logical_not(scale_binding_3 &lt; 0))):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        raise ValueError(&quot;DomainError: log of a negative real value&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    ppl_prior_b_mean_log_scale = np.log(scale_binding_3)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    scale_binding_4 = 1.0 * b_rate</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if not np.all(np.all(np.logical_not(scale_binding_4 &lt; 0))):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        raise ValueError(&quot;DomainError: log of a negative real value&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    ppl_prior_b_spread_log_scale = np.log(scale_binding_4)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    def lane_conditions(lane_input_1, lane_input_2):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        return (bool(lane_input_2 &gt; 0),)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    lane_conditions_2 = np.asarray([lane_conditions(entry, noise) for entry in y], dtype=bool).reshape((-1, 1))</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    lanes = np.flatnonzero(lane_conditions_2[:, 0])</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    lanes_2 = np.flatnonzero(~lane_conditions_2[:, 0])</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    ppl_pw_y_resp_lanes_1 = lanes</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    ppl_pw_y_resp_lanes_2 = lanes_2</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    ppl_pw_y_resp_lane_order = np.argsort(np.concatenate((lanes, lanes_2,)), kind=&quot;stable&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    return PreparedData({&quot;ppl_last_a_z&quot;: StaticInt(ppl_last_a_z), &quot;ppl_first_b_z&quot;: StaticInt(ppl_first_b_z), &quot;ppl_last_b_z&quot;: StaticInt(ppl_last_b_z), &quot;y&quot;: np.asarray(y, dtype=np.float64), &quot;noise&quot;: noise, &quot;_ppl_pw_y_resp_lanes_1&quot;: np.asarray(ppl_pw_y_resp_lanes_1, dtype=np.int64), &quot;_ppl_pw_y_resp_lanes_2&quot;: np.asarray(ppl_pw_y_resp_lanes_2, dtype=np.int64), &quot;_ppl_pw_y_resp_lane_order&quot;: np.asarray(ppl_pw_y_resp_lane_order, dtype=np.int64), &quot;location_binding&quot;: location_binding, &quot;scale_binding&quot;: scale_binding, &quot;ppl_prior_a_mean_log_scale&quot;: ppl_prior_a_mean_log_scale, &quot;ppl_prior_a_spread_log_scale&quot;: ppl_prior_a_spread_log_scale, &quot;scale_binding_2&quot;: scale_binding_2, &quot;location_binding_2&quot;: location_binding_2, &quot;scale_binding_3&quot;: scale_binding_3, &quot;ppl_prior_b_mean_log_scale&quot;: ppl_prior_b_mean_log_scale, &quot;ppl_prior_b_spread_log_scale&quot;: ppl_prior_b_spread_log_scale, &quot;scale_binding_4&quot;: scale_binding_4, &quot;n&quot;: StaticInt(n)})</span></span>
<span class="line"></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">def model(_entry: str, unconstrained: ArrayLike, **prepared: ArrayLike) -&gt; Any:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    &quot;&quot;&quot;Shared model computation. The generated entry wrappers select a static output.&quot;&quot;&quot;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    ppl_last_a_z = prepared[&quot;ppl_last_a_z&quot;]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    ppl_first_b_z = prepared[&quot;ppl_first_b_z&quot;]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    ppl_last_b_z = prepared[&quot;ppl_last_b_z&quot;]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    y = prepared[&quot;y&quot;]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    noise = prepared[&quot;noise&quot;]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    _ppl_pw_y_resp_lanes_1 = prepared[&quot;_ppl_pw_y_resp_lanes_1&quot;]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    _ppl_pw_y_resp_lanes_2 = prepared[&quot;_ppl_pw_y_resp_lanes_2&quot;]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    _ppl_pw_y_resp_lane_order = prepared[&quot;_ppl_pw_y_resp_lane_order&quot;]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    location_binding = prepared[&quot;location_binding&quot;]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    scale_binding = prepared[&quot;scale_binding&quot;]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    ppl_prior_a_mean_log_scale = prepared[&quot;ppl_prior_a_mean_log_scale&quot;]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    ppl_prior_a_spread_log_scale = prepared[&quot;ppl_prior_a_spread_log_scale&quot;]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    scale_binding_2 = prepared[&quot;scale_binding_2&quot;]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    location_binding_2 = prepared[&quot;location_binding_2&quot;]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    scale_binding_3 = prepared[&quot;scale_binding_3&quot;]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    ppl_prior_b_mean_log_scale = prepared[&quot;ppl_prior_b_mean_log_scale&quot;]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    ppl_prior_b_spread_log_scale = prepared[&quot;ppl_prior_b_spread_log_scale&quot;]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    scale_binding_4 = prepared[&quot;scale_binding_4&quot;]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    n = prepared[&quot;n&quot;]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if not (jnp.asarray(unconstrained).ndim == 1 and (jnp.asarray(unconstrained).dtype == jnp.float64)):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        raise ValueError(&quot;authored argument requires AbstractVector{Float64}&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    unconstrained = jnp.asarray(unconstrained)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if not (jnp.asarray(ppl_last_a_z).ndim == 0 and (jnp.asarray(ppl_last_a_z).dtype == jnp.int64)):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        raise ValueError(&quot;authored argument requires Int64&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if not (jnp.asarray(ppl_first_b_z).ndim == 0 and (jnp.asarray(ppl_first_b_z).dtype == jnp.int64)):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        raise ValueError(&quot;authored argument requires Int64&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if not (jnp.asarray(ppl_last_b_z).ndim == 0 and (jnp.asarray(ppl_last_b_z).dtype == jnp.int64)):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        raise ValueError(&quot;authored argument requires Int64&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if not (jnp.asarray(y).ndim == 1 and (jnp.asarray(y).dtype == jnp.float64)):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        raise ValueError(&quot;authored argument requires AbstractVector{Float64}&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    y = jnp.asarray(y)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    _ppl_pw_y_resp_lanes_1 = jnp.asarray(_ppl_pw_y_resp_lanes_1)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    _ppl_pw_y_resp_lanes_2 = jnp.asarray(_ppl_pw_y_resp_lanes_2)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    _ppl_pw_y_resp_lane_order = jnp.asarray(_ppl_pw_y_resp_lane_order)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if not (jnp.asarray(ppl_prior_a_mean_log_scale).ndim == 0 and (jnp.asarray(ppl_prior_a_mean_log_scale).dtype == jnp.float64)):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        raise ValueError(&quot;authored argument requires Float64&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if not (jnp.asarray(ppl_prior_a_spread_log_scale).ndim == 0 and (jnp.asarray(ppl_prior_a_spread_log_scale).dtype == jnp.float64)):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        raise ValueError(&quot;authored argument requires Float64&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if not (jnp.asarray(ppl_prior_b_mean_log_scale).ndim == 0 and (jnp.asarray(ppl_prior_b_mean_log_scale).dtype == jnp.float64)):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        raise ValueError(&quot;authored argument requires Float64&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if not (jnp.asarray(ppl_prior_b_spread_log_scale).ndim == 0 and (jnp.asarray(ppl_prior_b_spread_log_scale).dtype == jnp.float64)):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        raise ValueError(&quot;authored argument requires Float64&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if _entry in (&quot;log_density&quot;, &quot;log_prior&quot;, &quot;log_likelihood&quot;, &quot;constrain&quot;):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        holds_2 = (((1 &gt;= 1) &amp; (1 &lt;= unconstrained.shape[0]))) if not ((1) &gt;= 1 and (1) &lt;= unconstrained.shape[0]) else None</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        a_mean = unconstrained[0]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        holds_3 = (((2 &gt;= 1) &amp; (2 &lt;= unconstrained.shape[0]))) if not ((2) &gt;= 1 and (2) &lt;= unconstrained.shape[0]) else None</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        u_argument = unconstrained[1]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        _rk_check((holds_2, holds_3), (&quot;BoundsError: index outside array axis 1&quot;, &quot;BoundsError: index outside array axis 1&quot;))</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if not (jnp.asarray(u_argument).ndim == 0 and (jnp.asarray(u_argument).dtype == jnp.float64)):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            raise ValueError(&quot;authored argument requires Float64&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        a_spread_constrain = jnp.exp(u_argument)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        a_spread_checked_call = a_spread_constrain</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        a_spread = a_spread_checked_call</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        holds_4 = (((3 &gt;= 1) &amp; (3 &lt;= unconstrained.shape[0]))) if not ((3) &gt;= 1 and (3) &lt;= unconstrained.shape[0]) else None</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        b_mean = unconstrained[2]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        holds_5 = (((4 &gt;= 1) &amp; (4 &lt;= unconstrained.shape[0]))) if not ((4) &gt;= 1 and (4) &lt;= unconstrained.shape[0]) else None</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        u_argument_2 = unconstrained[3]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        _rk_check((holds_4, holds_5), (&quot;BoundsError: index outside array axis 1&quot;, &quot;BoundsError: index outside array axis 1&quot;))</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if not (jnp.asarray(u_argument_2).ndim == 0 and (jnp.asarray(u_argument_2).dtype == jnp.float64)):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            raise ValueError(&quot;authored argument requires Float64&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        b_spread_constrain = jnp.exp(u_argument_2)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        b_spread_checked_call = b_spread_constrain</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        b_spread = b_spread_checked_call</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if not ((ppl_last_a_z &lt; 5) or (1 &lt;= 5 and ppl_last_a_z &lt;= unconstrained.shape[0])):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            raise ValueError(&quot;BoundsError: range exceeds array bounds&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        a_z = unconstrained[(4 if 5 &lt;= ppl_last_a_z else 0):(ppl_last_a_z if 5 &lt;= ppl_last_a_z else 0)]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if _entry in (&quot;log_density&quot;, &quot;log_prior&quot;, &quot;log_likelihood&quot;):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        a = effect(</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            mean=(a_mean if _entry in (&quot;log_density&quot;, &quot;log_prior&quot;, &quot;log_likelihood&quot;) else None),</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            ppl_prior_mean_location=(location_binding if _entry in (&quot;log_density&quot;, &quot;log_prior&quot;) else None),</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            ppl_prior_mean_log_scale=(ppl_prior_a_mean_log_scale if _entry in (&quot;log_density&quot;, &quot;log_prior&quot;) else None),</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            ppl_prior_mean_scale=(scale_binding if _entry in (&quot;log_density&quot;, &quot;log_prior&quot;) else None),</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            ppl_prior_spread_log_scale=(ppl_prior_a_spread_log_scale if _entry in (&quot;log_density&quot;, &quot;log_prior&quot;) else None),</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            ppl_prior_spread_scale=(scale_binding_2 if _entry in (&quot;log_density&quot;, &quot;log_prior&quot;) else None),</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            spread=(a_spread if _entry in (&quot;log_density&quot;, &quot;log_prior&quot;, &quot;log_likelihood&quot;) else None),</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            z=(a_z if _entry in (&quot;log_density&quot;, &quot;log_prior&quot;, &quot;log_likelihood&quot;) else None),</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            outputs=tuple(</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                name for name, needed in (</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                    (&quot;ppl_prior_mean&quot;, (&quot;log_density&quot;, &quot;log_prior&quot;)),</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                    (&quot;ppl_prior_spread&quot;, (&quot;log_density&quot;, &quot;log_prior&quot;)),</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                    (&quot;ppl_prior_z&quot;, (&quot;log_density&quot;, &quot;log_prior&quot;)),</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                    (&quot;ppl_pw_prior_z&quot;, (&quot;log_density&quot;, &quot;log_prior&quot;)),</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                    (&quot;ppl_prior_mean_checked_call&quot;, (&quot;log_density&quot;, &quot;log_prior&quot;)),</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                    (&quot;ppl_prior_spread_checked_call&quot;, (&quot;log_density&quot;, &quot;log_prior&quot;)),</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                    (&quot;value&quot;, (&quot;log_density&quot;, &quot;log_likelihood&quot;)),</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                )</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                if _entry in needed</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            ),</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        )</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if _entry in (&quot;log_density&quot;, &quot;log_prior&quot;, &quot;log_likelihood&quot;, &quot;constrain&quot;):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if not ((ppl_last_b_z &lt; ppl_first_b_z) or (1 &lt;= ppl_first_b_z and ppl_last_b_z &lt;= unconstrained.shape[0])):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            raise ValueError(&quot;BoundsError: range exceeds array bounds&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        b_z = unconstrained[(ppl_first_b_z - 1 if ppl_first_b_z &lt;= ppl_last_b_z else 0):(ppl_last_b_z if ppl_first_b_z &lt;= ppl_last_b_z else 0)]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if _entry in (&quot;log_density&quot;, &quot;log_prior&quot;, &quot;log_likelihood&quot;):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        b = effect(</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            mean=(b_mean if _entry in (&quot;log_density&quot;, &quot;log_prior&quot;, &quot;log_likelihood&quot;) else None),</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            ppl_prior_mean_location=(location_binding_2 if _entry in (&quot;log_density&quot;, &quot;log_prior&quot;) else None),</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            ppl_prior_mean_log_scale=(ppl_prior_b_mean_log_scale if _entry in (&quot;log_density&quot;, &quot;log_prior&quot;) else None),</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            ppl_prior_mean_scale=(scale_binding_3 if _entry in (&quot;log_density&quot;, &quot;log_prior&quot;) else None),</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            ppl_prior_spread_log_scale=(ppl_prior_b_spread_log_scale if _entry in (&quot;log_density&quot;, &quot;log_prior&quot;) else None),</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            ppl_prior_spread_scale=(scale_binding_4 if _entry in (&quot;log_density&quot;, &quot;log_prior&quot;) else None),</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            spread=(b_spread if _entry in (&quot;log_density&quot;, &quot;log_prior&quot;, &quot;log_likelihood&quot;) else None),</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            z=(b_z if _entry in (&quot;log_density&quot;, &quot;log_prior&quot;, &quot;log_likelihood&quot;) else None),</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            outputs=tuple(</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                name for name, needed in (</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                    (&quot;ppl_prior_mean&quot;, (&quot;log_density&quot;, &quot;log_prior&quot;)),</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                    (&quot;ppl_prior_spread&quot;, (&quot;log_density&quot;, &quot;log_prior&quot;)),</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                    (&quot;ppl_prior_z&quot;, (&quot;log_density&quot;, &quot;log_prior&quot;)),</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                    (&quot;ppl_pw_prior_z&quot;, (&quot;log_density&quot;, &quot;log_prior&quot;)),</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                    (&quot;ppl_prior_mean_checked_call&quot;, (&quot;log_density&quot;, &quot;log_prior&quot;)),</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                    (&quot;ppl_prior_spread_checked_call&quot;, (&quot;log_density&quot;, &quot;log_prior&quot;)),</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                    (&quot;value&quot;, (&quot;log_density&quot;, &quot;log_likelihood&quot;)),</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                )</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                if _entry in needed</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            ),</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        )</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if _entry in (&quot;log_density&quot;, &quot;log_likelihood&quot;):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        def y_eta_cell(rkppl_leaf_1, rkppl_leaf_2):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            plate_value = rkppl_leaf_1 + rkppl_leaf_2</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            return plate_value</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        cell_shape = jnp.broadcast_shapes(a[&quot;value&quot;].shape[:1], b[&quot;value&quot;].shape[:1])</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        y_eta = (jnp.zeros(cell_shape, dtype=jnp.float64) if 0 in cell_shape else jax.vmap(y_eta_cell, in_axes=(0, 0))(_rk_broadcast_cell_axis(a[&quot;value&quot;], cell_shape), _rk_broadcast_cell_axis(b[&quot;value&quot;], cell_shape)))</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        lane_entries = jnp.asarray(y)[_ppl_pw_y_resp_lanes_1]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        lane_entries_2 = jnp.asarray(y_eta)[_ppl_pw_y_resp_lanes_1]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        def ppl_pw_y_resp_cell(y_2, y_eta_2, noise_2):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            location = 1.0 * y_eta_2</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            scale = 1.0 * noise_2</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            x = 1.0 * y_2</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            if not (jnp.asarray(location).ndim == 0 and (jnp.asarray(location).dtype == jnp.float64)):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                raise ValueError(&quot;authored argument requires Float64&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            if not (jnp.asarray(scale).ndim == 0 and (jnp.asarray(scale).dtype == jnp.float64)):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                raise ValueError(&quot;authored argument requires Float64&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            if not (jnp.asarray(x).ndim == 0 and (jnp.asarray(x).dtype == jnp.float64)):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                raise ValueError(&quot;authored argument requires Float64&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            log_scale = jnp.log(scale)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            standardized_z = (x - location) / jnp.where(jnp.logical_and(scale == 0, x == location), 1.0, scale)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            logpdf_z = standardized_z</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            standard_logpdf = -0.5 * np.log(2 * np.pi) - 0.5 * (logpdf_z * logpdf_z)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            logpdf_log_density = standard_logpdf - jnp.where(jnp.logical_and(scale == 0, x != location), 0.0, log_scale)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            ppl_density = logpdf_log_density</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            return ppl_density</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        cell_shape_2 = jnp.broadcast_shapes(lane_entries.shape[:1], lane_entries_2.shape[:1])</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        plate_part = (jnp.zeros(cell_shape_2, dtype=jnp.float64) if 0 in cell_shape_2 else jax.vmap(ppl_pw_y_resp_cell, in_axes=(0, 0, None))(_rk_broadcast_cell_axis(lane_entries, cell_shape_2), _rk_broadcast_cell_axis(lane_entries_2, cell_shape_2), noise))</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        lane_entries_3 = jnp.asarray(y)[_ppl_pw_y_resp_lanes_2]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        lane_entries_4 = jnp.asarray(y_eta)[_ppl_pw_y_resp_lanes_2]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        def ppl_pw_y_resp_cell_2(y_2, y_eta_2, noise_2):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            ppl_density = -jnp.inf</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            return ppl_density</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        cell_shape_3 = jnp.broadcast_shapes(lane_entries_3.shape[:1], lane_entries_4.shape[:1])</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        plate_part_2 = (jnp.zeros(cell_shape_3, dtype=jnp.float64) if 0 in cell_shape_3 else jax.vmap(ppl_pw_y_resp_cell_2, in_axes=(0, 0, None))(_rk_broadcast_cell_axis(lane_entries_3, cell_shape_3), _rk_broadcast_cell_axis(lane_entries_4, cell_shape_3), noise))</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        ppl_pw_y_resp = jnp.concatenate((plate_part, plate_part_2,))[_ppl_pw_y_resp_lane_order]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        ppl_lik_y_resp = jnp.sum(ppl_pw_y_resp)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if _entry in (&quot;log_density&quot;, &quot;log_prior&quot;):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        prior = a[&quot;ppl_prior_mean&quot;] + a[&quot;ppl_prior_spread&quot;] + b[&quot;ppl_prior_mean&quot;] + b[&quot;ppl_prior_spread&quot;] + a[&quot;ppl_prior_z&quot;] + b[&quot;ppl_prior_z&quot;]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if _entry in (&quot;log_density&quot;, &quot;log_jacobian&quot;):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        u_argument_3 = unconstrained[1]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if not (jnp.asarray(u_argument_3).ndim == 0 and (jnp.asarray(u_argument_3).dtype == jnp.float64)):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            raise ValueError(&quot;authored argument requires Float64&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        a_spread_logjac_checked_call = u_argument_3</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        a_spread_logjac = a_spread_logjac_checked_call</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        u_argument_4 = unconstrained[3]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if not (jnp.asarray(u_argument_4).ndim == 0 and (jnp.asarray(u_argument_4).dtype == jnp.float64)):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            raise ValueError(&quot;authored argument requires Float64&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        b_spread_logjac_checked_call = u_argument_4</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        b_spread_logjac = b_spread_logjac_checked_call</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        log_jacobian_2 = a_spread_logjac + b_spread_logjac</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if _entry in (&quot;log_density&quot;,):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        posterior = prior + ppl_lik_y_resp + log_jacobian_2</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if _entry == &quot;log_density&quot;:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if not (jnp.asarray(location_binding).ndim == 0 and (jnp.asarray(location_binding).dtype == jnp.float64)):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            raise ValueError(&quot;authored argument requires Float64&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if not (jnp.asarray(scale_binding).ndim == 0 and (jnp.asarray(scale_binding).dtype == jnp.float64)):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            raise ValueError(&quot;authored argument requires Float64&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if not (jnp.asarray(a_mean).ndim == 0 and (jnp.asarray(a_mean).dtype == jnp.float64)):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            raise ValueError(&quot;authored argument requires Float64&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if not (jnp.asarray(scale_binding_2).ndim == 0 and (jnp.asarray(scale_binding_2).dtype == jnp.float64)):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            raise ValueError(&quot;authored argument requires Float64&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if not (jnp.asarray(a_spread).ndim == 0 and (jnp.asarray(a_spread).dtype == jnp.float64)):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            raise ValueError(&quot;authored argument requires Float64&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if not (jnp.asarray(location_binding_2).ndim == 0 and (jnp.asarray(location_binding_2).dtype == jnp.float64)):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            raise ValueError(&quot;authored argument requires Float64&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if not (jnp.asarray(scale_binding_3).ndim == 0 and (jnp.asarray(scale_binding_3).dtype == jnp.float64)):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            raise ValueError(&quot;authored argument requires Float64&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if not (jnp.asarray(b_mean).ndim == 0 and (jnp.asarray(b_mean).dtype == jnp.float64)):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            raise ValueError(&quot;authored argument requires Float64&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if not (jnp.asarray(scale_binding_4).ndim == 0 and (jnp.asarray(scale_binding_4).dtype == jnp.float64)):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            raise ValueError(&quot;authored argument requires Float64&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if not (jnp.asarray(b_spread).ndim == 0 and (jnp.asarray(b_spread).dtype == jnp.float64)):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            raise ValueError(&quot;authored argument requires Float64&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if not (unconstrained.size == ppl_last_b_z):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            raise ValueError(&quot;[layout] packed length ≠ layout total: a packed point holds the coordinates of the binding whose layout packed it&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        return jnp.asarray(posterior, dtype=jnp.float64)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if _entry == &quot;log_prior&quot;:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if not (unconstrained.size == ppl_last_b_z):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            raise ValueError(&quot;[layout] packed length ≠ layout total: a packed point holds the coordinates of the binding whose layout packed it&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        return jnp.asarray(prior, dtype=jnp.float64)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if _entry == &quot;log_likelihood&quot;:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if not (unconstrained.size == ppl_last_b_z):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            raise ValueError(&quot;[layout] packed length ≠ layout total: a packed point holds the coordinates of the binding whose layout packed it&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        return jnp.asarray(ppl_lik_y_resp, dtype=jnp.float64)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if _entry == &quot;log_jacobian&quot;:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if not (unconstrained.size == ppl_last_b_z):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            raise ValueError(&quot;[layout] packed length ≠ layout total: a packed point holds the coordinates of the binding whose layout packed it&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        return jnp.asarray(log_jacobian_2, dtype=jnp.float64)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if _entry == &quot;constrain&quot;:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if not (unconstrained.size == ppl_last_b_z):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            raise ValueError(&quot;[layout] packed length ≠ layout total: a packed point holds the coordinates of the binding whose layout packed it&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        return {&quot;a&quot;: {&quot;mean&quot;: jnp.asarray(a_mean, dtype=jnp.float64), &quot;spread&quot;: jnp.asarray(a_spread, dtype=jnp.float64), &quot;z&quot;: jnp.asarray(a_z)}, &quot;b&quot;: {&quot;mean&quot;: jnp.asarray(b_mean, dtype=jnp.float64), &quot;spread&quot;: jnp.asarray(b_spread, dtype=jnp.float64), &quot;z&quot;: jnp.asarray(b_z)}}</span></span>
<span class="line"></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">def log_density(unconstrained: ArrayLike, **prepared: ArrayLike) -&gt; jax.Array:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    &quot;&quot;&quot;The log density a sampler targets at \`unconstrained\`, the packed unconstrained parameters (length \`dimension(prepared)\`), for the data \`prepare_data\` returned: \`f(u, **prepared)\`.</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    The sum of \`log_prior\`, \`log_likelihood\` and \`log_jacobian\`.</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    &quot;&quot;&quot;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    return model(&quot;log_density&quot;, unconstrained, **prepared)</span></span>
<span class="line"></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">def log_prior(unconstrained: ArrayLike, **prepared: ArrayLike) -&gt; jax.Array:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    &quot;&quot;&quot;The log prior density of the constrained parameters at \`unconstrained\`, the packed unconstrained parameters (length \`dimension(prepared)\`), for the data \`prepare_data\` returned: \`f(u, **prepared)\`.&quot;&quot;&quot;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    return model(&quot;log_prior&quot;, unconstrained, **prepared)</span></span>
<span class="line"></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">def log_likelihood(unconstrained: ArrayLike, **prepared: ArrayLike) -&gt; jax.Array:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    &quot;&quot;&quot;The log likelihood of the observations at \`unconstrained\`, the packed unconstrained parameters (length \`dimension(prepared)\`), for the data \`prepare_data\` returned: \`f(u, **prepared)\`.&quot;&quot;&quot;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    return model(&quot;log_likelihood&quot;, unconstrained, **prepared)</span></span>
<span class="line"></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">def log_jacobian(unconstrained: ArrayLike, **prepared: ArrayLike) -&gt; jax.Array:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    &quot;&quot;&quot;The log Jacobian of the constraining transforms at \`unconstrained\`, the packed unconstrained parameters (length \`dimension(prepared)\`), for the data \`prepare_data\` returned: \`f(u, **prepared)\`.&quot;&quot;&quot;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    return model(&quot;log_jacobian&quot;, unconstrained, **prepared)</span></span>
<span class="line"></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">def constrain(unconstrained: ArrayLike, **prepared: ArrayLike) -&gt; dict:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    &quot;&quot;&quot;The constrained value of each parameter, and of each requested value, at \`unconstrained\`, the packed unconstrained parameters (length \`dimension(prepared)\`), for the data \`prepare_data\` returned: \`f(u, **prepared)\`. Returns a dict, a submodel&#39;s values nested under its name (a submodel call&#39;s own value under \`return\` there):</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    - \`a.mean\`: Mean of the effect.</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    - \`a.spread\`: Spread of the members around the mean.</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    - \`b.mean\`: Mean of the effect.</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    - \`b.spread\`: Spread of the members around the mean.</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    - \`a.z\`: Standardised member deviations.</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    - \`b.z\`: Standardised member deviations.</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    &quot;&quot;&quot;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    return model(&quot;constrain&quot;, unconstrained, **prepared)</span></span>
<span class="line"></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">def _rk_batched_gradient(density: Any, positions: ArrayLike, data: Any) -&gt; tuple:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    return jax.vmap(jax.value_and_grad(lambda p: density(p, **data)))(positions)</span></span>
<span class="line"></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">def bind_gradient(density: Any, prepared: Any, *, device: Any = None, memory_budget_bytes: int | None = None,</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                  compiler_options: dict[str, Any] | None = None) -&gt; Any:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    &quot;&quot;&quot;Bind a batched value-and-gradient to prepared data on one device.</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    Call the result with a floating-point array whose leading axis is chains.</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    The first call at a shape and dtype runs one feasible layout. An explicit</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    gradient.calibrate(positions, repeats=3) measures eligible layouts and</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    installs its winner for subsequent calls on this binding. It returns the</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    timing rows, winner first (empty without a layout selector). Overlapping</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    pilot timings trigger 12 interleaved rounds among the close contenders.</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    memory_budget_bytes limits the executable&#39;s planned device buffer bytes.</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    The device allocator, other live arrays and backend overhead are separate.</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    compiler_options is copied at binding and passed to the outer jax.jit for</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    every shape and calibration candidate. None keeps JAX&#39;s defaults.</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    &quot;&quot;&quot;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    from copy import deepcopy</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    from functools import partial</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    from operator import index</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    from threading import RLock</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if memory_budget_bytes is not None:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        memory_budget_bytes = index(memory_budget_bytes)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if memory_budget_bytes &lt; 0:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            raise ValueError(&quot;memory_budget_bytes must be nonnegative&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    compiler_options = deepcopy(compiler_options)</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    # Calibration and execution must see the same bound values, even if the</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    # caller later edits a host array. JAX arrays already have value semantics.</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    immutable = {id(x): x for x in jax.tree_util.tree_leaves(prepared) if isinstance(x, jax.Array)}</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    data = deepcopy(prepared, immutable)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    # The compiled program takes the data as a few flat arrays, also when the</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    # caller passes a plain dict.</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    if not isinstance(data, PreparedData):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        data = PreparedData(data)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    measure, layout_variants = None, None</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    confirm_layouts = None</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    programs = {}</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    lock = RLock()</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    def signature(positions):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if not hasattr(positions, &quot;dtype&quot;):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            positions = np.asarray(positions)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if not positions.shape or positions.shape[0] == 0:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            raise ValueError(&quot;positions must have a nonempty leading chain axis&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        dtype = jax.dtypes.canonicalize_dtype(positions.dtype)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if not jnp.issubdtype(dtype, jnp.floating):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            raise TypeError(&quot;positions must have a real floating-point dtype&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        target = device</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if target is None:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            if isinstance(positions, jax.Array):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                devices = positions.devices()</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                if len(devices) != 1:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                    raise ValueError(&quot;specify a device for sharded positions&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                target = next(iter(devices))</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            else:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                # Respect jax.default_device for host positions.</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                target = jax.config.jax_default_device</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                if target is None or isinstance(target, str):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                    target = jax.local_devices(backend=target)[0]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        return (target, tuple(positions.shape), dtype, getattr(positions, &quot;weak_type&quot;, False)), positions</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    def compile_program(chosen, key):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        target, shape, dtype, weak = key</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        sharding = jax.sharding.SingleDeviceSharding(target)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        function = jax.tree_util.Partial(density)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        batch = jax.jit(_rk_batched_gradient, in_shardings=sharding,</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                        compiler_options=compiler_options)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        abstract_positions = jax.ShapeDtypeStruct(shape, dtype, sharding=sharding, weak_type=weak)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        program = batch.lower(function, abstract_positions, chosen).compile()</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if memory_budget_bytes is not None:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            try:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                stats = program.memory_analysis()</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            except NotImplementedError as error:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                raise MemoryError(&quot;backend cannot estimate gradient buffer bytes&quot;) from error</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            size = getattr(stats, &quot;total_allocation_bytes&quot;, None)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            if size is None or size &lt; 0:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                raise MemoryError(&quot;backend did not report planned device buffer bytes&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            if size &gt; memory_budget_bytes:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                raise MemoryError(f&quot;gradient requires {size} planned bytes, budget is {memory_budget_bytes}&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        device_data = jax.device_put(chosen, target)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        return lambda positions: program(function, positions, device_data)</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    supplied = (&quot;supplied&quot;, None, None, None)</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    def alternatives():</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if layout_variants is not None:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            for name, groups, sequential, mode, chosen, _ in layout_variants(data, None):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                yield (name, groups, sequential, mode), chosen</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    def candidates():</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        yield supplied, data</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        for layout, chosen in alternatives():</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            if chosen is not data:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                yield layout, chosen</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    def gradient(positions):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        key, positions = signature(positions)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        with lock:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            _, program = programs.get(key, (supplied, None))</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            if program is None:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                failure = None</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                for layout, chosen in candidates():</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                    try:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                        program = compile_program(chosen, key)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                        result = jax.block_until_ready(program(jax.device_put(positions, key[0])))</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                    except (MemoryError, jax.errors.JaxRuntimeError) as error:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                        if not isinstance(error, MemoryError) and &quot;RESOURCE_EXHAUSTED&quot; not in str(error):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                            raise</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                        failure = str(error)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                        program = None</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                        continue</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                    programs[key] = layout, program</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                    return result</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                raise MemoryError(f&quot;no gradient layout fit on {key[0]}: {failure}&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        return program(jax.device_put(positions, key[0]))</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    def same_as_supplied(chosen):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        # Selectors share the bound model data. Compare only changed layout</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        # metadata, including the members and widths of a caller&#39;s own groups.</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        for name, value in chosen.items():</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            original = data.get(name)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            if value is original:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                continue</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            if name == &quot;_rk_plate_layout&quot;:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                value = {k: v for k, v in value.items() if v is not None}</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                original = {k: v for k, v in (original or {}).items() if v is not None}</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            leaves, tree = jax.tree_util.tree_flatten(value)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            others, other_tree = jax.tree_util.tree_flatten(original)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            if tree != other_tree or any(a is not b and not np.array_equal(a, b)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                                         for a, b in zip(leaves, others)):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                return False</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        return True</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    def calibration_candidates(active):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        found = False</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        for layout, chosen in alternatives():</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            current = same_as_supplied(chosen) if active == supplied else layout == active</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            found = found or current</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            yield layout, chosen, current</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if not found:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            # A caller can supply a partition outside the default search.</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            yield supplied, data, True</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    def confirm(finalists, rows, steps):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        confirmed = confirm_layouts(finalists, rows, steps, 12)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if not confirmed:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            return None</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        confirmed.sort(key=lambda k: rows[k][&quot;confirmation_median_seconds&quot;])</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        current = next((k for k in confirmed if rows[k][&quot;current&quot;]), None)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if current is None:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            return confirmed[0], &quot;confirmation&quot;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        baseline = rows[current][&quot;confirmation_samples_seconds&quot;]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        median = rows[current][&quot;confirmation_median_seconds&quot;]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        for k in confirmed:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            if rows[k][&quot;confirmation_median_seconds&quot;] &gt;= median:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                break</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            samples = rows[k][&quot;confirmation_samples_seconds&quot;]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            if sum(a &lt; b for a, b in zip(samples, baseline)) &gt;= 10:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                return k, &quot;paired_win&quot;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        return current, &quot;retain_current&quot;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    def select(rows, steps):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        order = sorted(steps, key=lambda k: rows[k][&quot;median_seconds&quot;])</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        quartiles = {k: np.percentile(rows[k][&quot;samples_seconds&quot;], (25, 75)) for k in order}</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        while order:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            low, high = quartiles[order[0]]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            finalists = [k for k in order if quartiles[k][0] &lt;= high and low &lt;= quartiles[k][1]]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            if len(finalists) == 1:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                return finalists[0], &quot;pilot&quot;</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            winner = confirm(finalists, rows, steps)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            if winner is not None:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                return winner</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            # Every finalist ran out of memory. Compare the remaining pilots.</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            order = [k for k in order if k in steps]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        errors = &quot;, &quot;.join(dict.fromkeys(row[&quot;error&quot;] for row in rows.values()))</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        raise RuntimeError(f&quot;bind_gradient: no candidate ran on this device: {errors}&quot;)</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    def calibrate(positions, repeats=3):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        repeats = index(repeats)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if repeats &lt; 1:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            raise ValueError(&quot;repeats must be positive&quot;)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        if measure is None:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            gradient(positions)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            return []</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        key, positions = signature(positions)</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">        with lock:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            active, program = programs.get(key, (supplied, None))</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            batch = jax.device_put(positions, key[0])</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            rows, steps = {}, {}</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            for layout, chosen, current in calibration_candidates(active):</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                def build():</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                    if current and program is not None:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                        return partial(program, batch)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                    bound_data = data if current and active == supplied else chosen</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                    executable = compile_program(bound_data, key)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                    return partial(executable, batch)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                step, row = measure(layout, len(positions), build, repeats)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                row.update(current=current, confirmation_samples_seconds=[], confirmation_median_seconds=None)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                rows[layout] = row</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                if step is not None:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                    steps[layout] = step</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                    row[&quot;seconds&quot;] = row[&quot;median_seconds&quot;]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">                row[&quot;fit_seconds&quot;] = row[&quot;seconds&quot;]</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            winner, reason = select(rows, steps)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            programs[key] = winner, steps[winner].func</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            first = rows.pop(winner)</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            first[&quot;selection_reason&quot;] = reason</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">            return [first, *sorted(rows.values(), key=lambda r: (r[&quot;error&quot;] is not None, r[&quot;seconds&quot;]))]</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    gradient.calibrate = calibrate</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    return gradient</span></span>
<span class="line"></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">def dimension(prepared: dict) -&gt; int:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    &quot;&quot;&quot;The length of \`unconstrained\` for the data \`prepared\` (what \`prepare_data\` returned).&quot;&quot;&quot;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    return int(prepared[&quot;ppl_last_b_z&quot;])</span></span>
<span class="line"></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">def parameters(prepared: dict) -&gt; dict:</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    &quot;&quot;&quot;Each parameter&#39;s 0-based \`start\`/\`stop\` in \`unconstrained\`, its transform and dimensions,</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    for the data \`prepared\` (what \`prepare_data\` returned).&quot;&quot;&quot;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">    return {&quot;a.mean&quot;: {&quot;start&quot;: 0, &quot;stop&quot;: 1, &quot;transform&quot;: &quot;identity&quot;, &quot;dims&quot;: ()}, &quot;a.spread&quot;: {&quot;start&quot;: 1, &quot;stop&quot;: 2, &quot;transform&quot;: &quot;exp&quot;, &quot;dims&quot;: ()}, &quot;b.mean&quot;: {&quot;start&quot;: 2, &quot;stop&quot;: 3, &quot;transform&quot;: &quot;identity&quot;, &quot;dims&quot;: ()}, &quot;b.spread&quot;: {&quot;start&quot;: 3, &quot;stop&quot;: 4, &quot;transform&quot;: &quot;exp&quot;, &quot;dims&quot;: ()}, &quot;a.z&quot;: {&quot;start&quot;: 4, &quot;stop&quot;: int(prepared[&quot;ppl_last_a_z&quot;]), &quot;transform&quot;: &quot;identity&quot;, &quot;dims&quot;: (int(prepared[&quot;n&quot;]),)}, &quot;b.z&quot;: {&quot;start&quot;: int(prepared[&quot;ppl_first_b_z&quot;]) - 1, &quot;stop&quot;: int(prepared[&quot;ppl_last_b_z&quot;]), &quot;transform&quot;: &quot;identity&quot;, &quot;dims&quot;: (int(prepared[&quot;n&quot;]),)}}</span></span></code></pre></div>`,8)]])}]]);export{i as __pageData,a as default};