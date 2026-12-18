import{at as e,it as t,n,yt as r}from"./chunks/framework.CVI0971Z.js";var i=JSON.parse(`{"title":"One simplex per index in C++","description":"","frontmatter":{},"headers":[],"relativePath":"cpp-rkppl-cells.md","filePath":"cpp-rkppl-cells.md","lastUpdated":0}`),a=n({name:`cpp-rkppl-cells.md`},[[`render`,function(n,i,a,o,s,c){return r(),t(`div`,null,[...i[0]||=[e(`<h1 id="One-simplex-per-index-in-C" tabindex="-1">One simplex per index in C++ <a class="header-anchor" href="#One-simplex-per-index-in-C" aria-label="Permalink to “One simplex per index in C++”">​</a></h1><p>From ReactiveKernelsPPL 0.2.78, a plate can draw a separate simplex for each observation. Here <code>y[i]</code> measures the first component of <code>theta[i]</code> with Gaussian noise. Define the draws inside the plate and observe <code>y</code> after it. Then emit the <a href="./cpp-rkppl">data and sampler entries</a>:</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">using</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> ReactiveKernels, ReactiveKernelsPPL</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">model </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> @rkppl</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">    @plate</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> for</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> i </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">in</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> eachindex</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(y)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        theta[i] </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">~</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> Dirichlet</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(n, a)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    end</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    y </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.~</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> Normal</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">.(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">getindex</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">.(theta, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">), </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">0.2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">end</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">bound </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> model</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(; n </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, a </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 1.5</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">|</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (; y </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> [</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">0.1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">0.6</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">])</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">built </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> build_kernel</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(bound)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">data </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> cpp_source</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(built, bound; want </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> :data</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, name </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> :prepare</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">sampler </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> cpp_source</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(built, bound; want </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> :sampler</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, name </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> :log_density</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">)</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">print</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">cpp_header</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(data), </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">cpp_header</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(sampler))</span></span></code></pre></div><div class="language-" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang"></span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">#ifndef RK_CPP_C_HEADER_prepare_INCLUDED</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">#define RK_CPP_C_HEADER_prepare_INCLUDED</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">#include &lt;stdint.h&gt;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">#include &lt;stdbool.h&gt;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">#ifndef RK_CPP_WORKSPACE_TYPEDEF</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">#define RK_CPP_WORKSPACE_TYPEDEF</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">typedef struct rk_cpp_workspace rk_cpp_workspace;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">#endif</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">typedef struct prepare_inputs_rk_y {</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  const double* data;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  int64_t length;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">} prepare_inputs_rk_y;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">typedef struct prepare_inputs {</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  double rk_a;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  int64_t rk_n;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  prepare_inputs_rk_y rk_y;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">} prepare_inputs;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">typedef struct prepare_outputs_rk__rkppl_latent_theta_offsets {</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  int64_t* data;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  int64_t capacity;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  int64_t length;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">} prepare_outputs_rk__rkppl_latent_theta_offsets;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">typedef struct prepare_outputs_rk__rkppl_latent_theta_shapes_element {</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  int64_t item_1;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">} prepare_outputs_rk__rkppl_latent_theta_shapes_element;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">typedef struct prepare_outputs_rk__rkppl_latent_theta_shapes {</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  prepare_outputs_rk__rkppl_latent_theta_shapes_element* data;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  int64_t capacity;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  int64_t length;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">} prepare_outputs_rk__rkppl_latent_theta_shapes;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">typedef struct prepare_outputs_rk____rkppl_local_270248358393000004 {</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  int64_t* data;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  int64_t capacity;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  int64_t length;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">} prepare_outputs_rk____rkppl_local_270248358393000004;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">typedef struct prepare_outputs_rk___plate_argument_160671738732000029 {</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  int64_t* data;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  int64_t capacity;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  int64_t length;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">} prepare_outputs_rk___plate_argument_160671738732000029;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">typedef struct prepare_outputs_rk___plate_argument_160671738732000038 {</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  int64_t* data;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  int64_t capacity;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  int64_t length;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">} prepare_outputs_rk___plate_argument_160671738732000038;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">typedef struct prepare_outputs_rk___plate_argument_160671738732000045 {</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  int64_t* data;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  int64_t capacity;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  int64_t length;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">} prepare_outputs_rk___plate_argument_160671738732000045;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">typedef struct prepare_outputs_rk___plate_argument_160671738732000052 {</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  int64_t* data;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  int64_t capacity;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  int64_t length;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">} prepare_outputs_rk___plate_argument_160671738732000052;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">typedef struct prepare_outputs {</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  prepare_outputs_rk__rkppl_latent_theta_offsets rk__rkppl_latent_theta_offsets;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  prepare_outputs_rk__rkppl_latent_theta_shapes rk__rkppl_latent_theta_shapes;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  int64_t rk__rkppl_latent_theta_size;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  prepare_outputs_rk____rkppl_local_270248358393000004 rk____rkppl_local_270248358393000004;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  prepare_outputs_rk___plate_argument_160671738732000029 rk___plate_argument_160671738732000029;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  prepare_outputs_rk___plate_argument_160671738732000038 rk___plate_argument_160671738732000038;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  prepare_outputs_rk___plate_argument_160671738732000045 rk___plate_argument_160671738732000045;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  prepare_outputs_rk___plate_argument_160671738732000052 rk___plate_argument_160671738732000052;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">} prepare_outputs;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">#ifdef __cplusplus</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">extern &quot;C&quot; {</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">#endif</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">int prepare(const prepare_inputs* rk_inputs, prepare_outputs* rk_outputs);</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">int prepare_ws(rk_cpp_workspace* rk_workspace, const prepare_inputs* rk_inputs, prepare_outputs* rk_outputs);</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">rk_cpp_workspace* prepare_workspace_new(void);</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">void prepare_workspace_free(rk_cpp_workspace* rk_workspace);</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">#ifdef __cplusplus</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">}</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">#endif</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">#endif</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">#ifndef RK_CPP_C_HEADER_log_density_INCLUDED</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">#define RK_CPP_C_HEADER_log_density_INCLUDED</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">#include &lt;stdint.h&gt;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">#include &lt;stdbool.h&gt;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">#ifndef RK_CPP_WORKSPACE_TYPEDEF</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">#define RK_CPP_WORKSPACE_TYPEDEF</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">typedef struct rk_cpp_workspace rk_cpp_workspace;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">#endif</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">typedef struct log_density_inputs_rk_unconstrained {</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  const double* data;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  int64_t length;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">} log_density_inputs_rk_unconstrained;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">typedef struct log_density_inputs_rk_y {</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  const double* data;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  int64_t length;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">} log_density_inputs_rk_y;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">typedef struct log_density_inputs_rk__rkppl_latent_theta_offsets {</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  const int64_t* data;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  int64_t length;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">} log_density_inputs_rk__rkppl_latent_theta_offsets;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">typedef struct log_density_inputs_rk__rkppl_latent_theta_shapes_element {</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  int64_t item_1;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">} log_density_inputs_rk__rkppl_latent_theta_shapes_element;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">typedef struct log_density_inputs_rk__rkppl_latent_theta_shapes {</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  const log_density_inputs_rk__rkppl_latent_theta_shapes_element* data;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  int64_t length;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">} log_density_inputs_rk__rkppl_latent_theta_shapes;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">typedef struct log_density_inputs_rk____rkppl_local_270248358393000004 {</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  const int64_t* data;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  int64_t length;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">} log_density_inputs_rk____rkppl_local_270248358393000004;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">typedef struct log_density_inputs_rk___plate_argument_160671738732000029 {</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  const int64_t* data;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  int64_t length;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">} log_density_inputs_rk___plate_argument_160671738732000029;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">typedef struct log_density_inputs_rk___plate_argument_160671738732000038 {</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  const int64_t* data;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  int64_t length;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">} log_density_inputs_rk___plate_argument_160671738732000038;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">typedef struct log_density_inputs_rk___plate_argument_160671738732000045 {</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  const int64_t* data;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  int64_t length;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">} log_density_inputs_rk___plate_argument_160671738732000045;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">typedef struct log_density_inputs_rk___plate_argument_160671738732000052 {</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  const int64_t* data;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  int64_t length;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">} log_density_inputs_rk___plate_argument_160671738732000052;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">typedef struct log_density_inputs {</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  log_density_inputs_rk_unconstrained rk_unconstrained;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  double rk_a;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  int64_t rk_n;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  log_density_inputs_rk_y rk_y;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  log_density_inputs_rk__rkppl_latent_theta_offsets rk__rkppl_latent_theta_offsets;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  log_density_inputs_rk__rkppl_latent_theta_shapes rk__rkppl_latent_theta_shapes;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  int64_t rk__rkppl_latent_theta_size;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  log_density_inputs_rk____rkppl_local_270248358393000004 rk____rkppl_local_270248358393000004;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  log_density_inputs_rk___plate_argument_160671738732000029 rk___plate_argument_160671738732000029;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  log_density_inputs_rk___plate_argument_160671738732000038 rk___plate_argument_160671738732000038;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  log_density_inputs_rk___plate_argument_160671738732000045 rk___plate_argument_160671738732000045;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  log_density_inputs_rk___plate_argument_160671738732000052 rk___plate_argument_160671738732000052;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">} log_density_inputs;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">typedef struct log_density_outputs {</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">  double rk_sampler;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">} log_density_outputs;</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">#ifdef __cplusplus</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">extern &quot;C&quot; {</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">#endif</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">int log_density(const log_density_inputs* rk_inputs, log_density_outputs* rk_outputs);</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">int log_density_ws(rk_cpp_workspace* rk_workspace, const log_density_inputs* rk_inputs, log_density_outputs* rk_outputs);</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">rk_cpp_workspace* log_density_workspace_new(void);</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">void log_density_workspace_free(rk_cpp_workspace* rk_workspace);</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">#ifdef __cplusplus</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">}</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">#endif</span></span>
<span class="line"><span style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;">#endif</span></span></code></pre></div><p>Each three-component simplex uses two unconstrained coordinates, so the sampler takes four coordinates in one vector. The data entry computes each simplex&#39;s shape, its offset in that vector and the total length once per data set. A negative extent returns status 1. The same source handles other plate and simplex sizes, including an empty plate and a simplex of length one, which uses no coordinates.</p><p>For a shared concentration vector use <code>Dirichlet(alpha)</code>. For a vector per index use <code>Dirichlet(alpha[i])</code>; the simplices can then have different lengths. The sampler applies Stan&#39;s simplex transform to each block. Its prior calls <code>loggamma</code>, so compiling the sampler requires the Boost headers.</p><h2 id="Limitations" tabindex="-1">Limitations <a class="header-anchor" href="#Limitations" aria-label="Permalink to “Limitations”">​</a></h2><p>A caller-defined <code>ParameterGeometry</code> per index translates when <code>constrain</code> and <code>logjac</code> are <code>@kernel</code> graphs. Calling a Julia callback instead raises a <code>ContractValidationError</code> naming the latent. <code>jax_source</code> can translate those callbacks.</p><p>C++ entries do not yet support dotted cell latents (<code>v[i] .~ Normal.(mu[i], 1)</code>), multivariate slices per index, a cell <code>LKJCholesky</code>, or an observation <code>y[i] ~ …</code> inside a plate over <code>eachindex(y)</code>.</p>`,9)]])}]]);export{i as __pageData,a as default};