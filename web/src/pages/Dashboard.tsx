import { useState } from "react"
import { useNavigate, Link } from "react-router-dom"
import { motion } from "framer-motion"
import { 
  ArrowRight, 
  Heart, 
  Brain, 
  Sparkles, 
  Upload, 
  Cpu, 
  CheckCircle2, 
  Activity,
  Layers,
  ChevronRight,
  ShieldAlert
} from "lucide-react"
import { Button } from "@/components/ui/button"

export function Dashboard() {
  const navigate = useNavigate()
  
  // Interactive layer selection for product preview
  const [activePreviewLayer, setActivePreviewLayer] = useState<"original" | "highlights" | "region">("highlights")

  const scrollToHowItWorks = () => {
    const elem = document.getElementById("how-it-works")
    if (elem) {
      elem.scrollIntoView({ behavior: "smooth" })
    }
  }

  return (
    <div className="w-full flex flex-col">
      {/* ========================================================= */}
      {/* 1. HERO SECTION */}
      {/* ========================================================= */}
      <section className="relative w-full border-b border-border bg-background min-h-[calc(100vh-4rem)] min-h-[calc(100svh-4rem)] flex items-center py-12 lg:py-16">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 w-full">
          <div className="grid lg:grid-cols-12 gap-10 lg:gap-14 xl:gap-16 items-center">
            
            {/* Left Column: Headline & CTAs */}
            <motion.div 
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.28 }}
              className="lg:col-span-7 space-y-6 text-left"
            >
              {/* Product Badge */}
              <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full border border-border bg-secondary/50 text-xs font-medium text-muted-foreground">
                <span className="w-1.5 h-1.5 rounded-full bg-foreground" />
                FetalSense AI · Research Platform
              </div>

              {/* Main Headline */}
              <h1 className="text-4xl sm:text-5xl lg:text-[52px] font-semibold tracking-tight text-foreground leading-[1.12]">
                A clearer way to explore fetal ultrasound.
              </h1>

              {/* Subtitle */}
              <p className="text-base sm:text-[17px] text-muted-foreground leading-relaxed max-w-xl font-normal">
                AI-assisted analysis of fetal heart and brain ultrasound images and cardiac videos, with visual insights to help you understand model predictions.
              </p>

              {/* CTAs */}
              <div className="flex flex-wrap items-center gap-3 pt-1">
                <Button
                  size="default"
                  onClick={() => navigate("/analysis")}
                  className="rounded-lg h-11 px-5 text-sm font-medium gap-2 shadow-xs hover:opacity-95 transition-all cursor-pointer"
                >
                  Get Started
                  <ArrowRight className="w-4 h-4" />
                </Button>

                <Button
                  variant="outline"
                  size="default"
                  onClick={scrollToHowItWorks}
                  className="rounded-lg h-11 px-5 text-sm font-medium text-foreground hover:bg-secondary transition-colors cursor-pointer"
                >
                  Explore How It Works
                </Button>
              </div>

              {/* Subtle metadata list */}
              <div className="pt-6 border-t border-border flex flex-wrap items-center gap-6 text-xs sm:text-sm text-muted-foreground">
                <div className="flex items-center gap-2">
                  <span className="w-1.5 h-1.5 rounded-full bg-foreground" />
                  <span>Cardiac 4-Chamber Analysis</span>
                </div>
                <div className="flex items-center gap-2">
                  <span className="w-1.5 h-1.5 rounded-full bg-foreground" />
                  <span>Cranial Plane Classification</span>
                </div>
                <div className="flex items-center gap-2">
                  <span className="w-1.5 h-1.5 rounded-full bg-foreground" />
                  <span>Grad-CAM Attribution</span>
                </div>
              </div>
            </motion.div>

            {/* Right Column: Hero Visual - Elegant Minimal Product Composition */}
            <motion.div 
              initial={{ opacity: 0, scale: 0.98 }}
              animate={{ opacity: 1, scale: 1 }}
              transition={{ duration: 0.35, delay: 0.05 }}
              className="lg:col-span-5 w-full max-w-md mx-auto lg:max-w-none"
            >
              <div className="rounded-xl border border-border bg-card/90 backdrop-blur-sm p-5 sm:p-6 shadow-xs space-y-4">
                
                {/* Visual Header */}
                <div className="flex items-center justify-between pb-3 border-b border-border">
                  <span className="font-semibold text-foreground text-sm">Analysis Modalities</span>
                  <span className="text-muted-foreground text-xs font-medium">Modular Pipeline</span>
                </div>

                {/* 3 Minimal Interface Elements */}
                <div className="space-y-3">
                  
                  {/* Element 1: Heart Analysis */}
                  <div className="p-3.5 sm:p-4 rounded-lg border border-border bg-background/80 hover:border-foreground/30 hover:bg-background/95 transition-all flex items-center justify-between gap-3.5 group">
                    <div className="flex items-center gap-3.5">
                      <div className="w-9 h-9 rounded-lg border border-border bg-secondary/40 flex items-center justify-center text-foreground shrink-0 group-hover:scale-105 transition-transform">
                        <Heart className="w-4.5 h-4.5 stroke-[1.6]" />
                      </div>
                      <div>
                        <h4 className="text-sm font-semibold text-foreground">Heart Analysis</h4>
                        <p className="text-xs text-muted-foreground mt-0.5">4-chamber view &amp; cardiac cine videos</p>
                      </div>
                    </div>
                    <span className="text-[11px] font-medium px-2 py-0.5 rounded border border-border bg-secondary/40 text-muted-foreground shrink-0">
                      Active
                    </span>
                  </div>

                  {/* Element 2: Brain Analysis */}
                  <div className="p-3.5 sm:p-4 rounded-lg border border-border bg-background/80 hover:border-foreground/30 hover:bg-background/95 transition-all flex items-center justify-between gap-3.5 group">
                    <div className="flex items-center gap-3.5">
                      <div className="w-9 h-9 rounded-lg border border-border bg-secondary/40 flex items-center justify-center text-foreground shrink-0 group-hover:scale-105 transition-transform">
                        <Brain className="w-4.5 h-4.5 stroke-[1.6]" />
                      </div>
                      <div>
                        <h4 className="text-sm font-semibold text-foreground">Brain Analysis</h4>
                        <p className="text-xs text-muted-foreground mt-0.5">Transventricular &amp; transthalamic planes</p>
                      </div>
                    </div>
                    <span className="text-[11px] font-medium px-2 py-0.5 rounded border border-border bg-secondary/40 text-muted-foreground shrink-0">
                      Active
                    </span>
                  </div>

                  {/* Element 3: AI Explanation */}
                  <div className="p-3.5 sm:p-4 rounded-lg border border-border bg-background/80 hover:border-foreground/30 hover:bg-background/95 transition-all flex items-center justify-between gap-3.5 group">
                    <div className="flex items-center gap-3.5">
                      <div className="w-9 h-9 rounded-lg border border-border bg-secondary/40 flex items-center justify-center text-foreground shrink-0 group-hover:scale-105 transition-transform">
                        <Sparkles className="w-4.5 h-4.5 stroke-[1.6]" />
                      </div>
                      <div>
                        <h4 className="text-sm font-semibold text-foreground">AI Explanation</h4>
                        <p className="text-xs text-muted-foreground mt-0.5">Grad-CAM visual highlights &amp; plain text</p>
                      </div>
                    </div>
                    <span className="text-[11px] font-medium px-2 py-0.5 rounded border border-border bg-secondary/40 text-muted-foreground shrink-0">
                      Explainable
                    </span>
                  </div>

                </div>

                {/* Quiet Footer Note */}
                <div className="pt-1.5 flex items-center justify-between text-xs text-muted-foreground">
                  <span>Standardized research workflows</span>
                  <Link 
                    to="/analysis" 
                    className="hover:text-foreground font-medium transition-colors flex items-center gap-1"
                  >
                    Open Workspace <ChevronRight className="w-3 h-3" />
                  </Link>
                </div>

              </div>
            </motion.div>

          </div>
        </div>
      </section>

      {/* ========================================================= */}
      {/* 2. CORE CAPABILITIES SECTION */}
      {/* ========================================================= */}
      <section id="features" className="w-full py-16 md:py-20 border-b border-border bg-background">
        <div className="max-w-6xl mx-auto px-4 sm:px-6 lg:px-8 space-y-10">
          
          {/* Section Header */}
          <div className="space-y-2 max-w-xl">
            <h2 className="text-2xl sm:text-[28px] font-semibold tracking-tight text-foreground">
              One platform. Multiple ways to analyze.
            </h2>
            <p className="text-[15px] text-muted-foreground leading-relaxed">
              Focused neural network pipelines for cardiac assessment, cranial plane verification, and interpretable feature highlights.
            </p>
          </div>

          {/* 3 Clean Columns */}
          <div className="grid md:grid-cols-3 gap-6">
            
            {/* Column 1: Heart Analysis */}
            <div className="p-6 bg-card border border-border rounded-lg hover:border-foreground/30 transition-colors flex flex-col justify-between space-y-5">
              <div className="space-y-3.5">
                <div className="w-8 h-8 rounded-md border border-border bg-secondary/30 flex items-center justify-center text-foreground">
                  <Heart className="w-4 h-4 stroke-[1.5]" />
                </div>
                <h3 className="text-lg font-semibold text-foreground">
                  Heart Analysis
                </h3>
                <p className="text-[14.5px] text-muted-foreground leading-relaxed">
                  Explore fetal cardiac ultrasound images and supported cardiac videos.
                </p>
              </div>

              <div className="pt-3 border-t border-border/60">
                <button
                  type="button"
                  onClick={() => navigate("/analysis?mode=heart")}
                  className="text-xs font-medium text-foreground hover:text-muted-foreground transition-colors flex items-center gap-1"
                >
                  Start analysis <ArrowRight className="w-3 h-3" />
                </button>
              </div>
            </div>

            {/* Column 2: Brain Analysis */}
            <div className="p-6 bg-card border border-border rounded-lg hover:border-foreground/30 transition-colors flex flex-col justify-between space-y-5">
              <div className="space-y-3.5">
                <div className="w-8 h-8 rounded-md border border-border bg-secondary/30 flex items-center justify-center text-foreground">
                  <Brain className="w-4 h-4 stroke-[1.5]" />
                </div>
                <h3 className="text-lg font-semibold text-foreground">
                  Brain Analysis
                </h3>
                <p className="text-[14.5px] text-muted-foreground leading-relaxed">
                  Analyze fetal brain ultrasound images and anatomical views.
                </p>
              </div>

              <div className="pt-3 border-t border-border/60">
                <button
                  type="button"
                  onClick={() => navigate("/analysis?mode=brain")}
                  className="text-xs font-medium text-foreground hover:text-muted-foreground transition-colors flex items-center gap-1"
                >
                  Start analysis <ArrowRight className="w-3 h-3" />
                </button>
              </div>
            </div>

            {/* Column 3: AI Explanation */}
            <div className="p-6 bg-card border border-border rounded-lg hover:border-foreground/30 transition-colors flex flex-col justify-between space-y-5">
              <div className="space-y-3.5">
                <div className="w-8 h-8 rounded-md border border-border bg-secondary/30 flex items-center justify-center text-foreground">
                  <Sparkles className="w-4 h-4 stroke-[1.5]" />
                </div>
                <h3 className="text-lg font-semibold text-foreground">
                  AI Explanation
                </h3>
                <p className="text-[14.5px] text-muted-foreground leading-relaxed">
                  Understand the model prediction through visual highlights and a plain-language explanation.
                </p>
              </div>

              <div className="pt-3 border-t border-border/60">
                <button
                  type="button"
                  onClick={() => navigate("/guide")}
                  className="text-xs font-medium text-foreground hover:text-muted-foreground transition-colors flex items-center gap-1"
                >
                  Learn more <ArrowRight className="w-3 h-3" />
                </button>
              </div>
            </div>

          </div>
        </div>
      </section>

      {/* ========================================================= */}
      {/* 3. HOW IT WORKS SECTION */}
      {/* ========================================================= */}
      <section id="how-it-works" className="w-full py-16 md:py-20 border-b border-border bg-secondary/15">
        <div className="max-w-6xl mx-auto px-4 sm:px-6 lg:px-8 space-y-10">
          
          {/* Header */}
          <div className="space-y-2 text-center max-w-lg mx-auto">
            <h2 className="text-2xl sm:text-[28px] font-semibold tracking-tight text-foreground">
              How It Works
            </h2>
            <p className="text-[14.5px] text-muted-foreground leading-relaxed">
              A transparent three-step workflow from input upload to interpretable result review.
            </p>
          </div>

          {/* Three Steps */}
          <div className="grid md:grid-cols-3 gap-6">
            
            {/* Step 1 */}
            <div className="p-6 bg-card border border-border rounded-lg space-y-3">
              <div className="flex items-center justify-between text-xs text-muted-foreground font-mono">
                <span>01 — Upload</span>
                <Upload className="w-4 h-4 stroke-[1.5] text-foreground" />
              </div>
              <h3 className="text-base font-semibold text-foreground pt-1">
                Choose input
              </h3>
              <p className="text-[14px] text-muted-foreground leading-relaxed">
                Choose a supported ultrasound image or cardiac video.
              </p>
            </div>

            {/* Step 2 */}
            <div className="p-6 bg-card border border-border rounded-lg space-y-3">
              <div className="flex items-center justify-between text-xs text-muted-foreground font-mono">
                <span>02 — Analyze</span>
                <Cpu className="w-4 h-4 stroke-[1.5] text-foreground" />
              </div>
              <h3 className="text-base font-semibold text-foreground pt-1">
                Run analysis
              </h3>
              <p className="text-[14px] text-muted-foreground leading-relaxed">
                Run the existing AI analysis pipeline.
              </p>
            </div>

            {/* Step 3 */}
            <div className="p-6 bg-card border border-border rounded-lg space-y-3">
              <div className="flex items-center justify-between text-xs text-muted-foreground font-mono">
                <span>03 — Review</span>
                <CheckCircle2 className="w-4 h-4 stroke-[1.5] text-foreground" />
              </div>
              <h3 className="text-base font-semibold text-foreground pt-1">
                Inspect findings
              </h3>
              <p className="text-[14px] text-muted-foreground leading-relaxed">
                Explore the prediction, visual highlights, and explanation.
              </p>
            </div>

          </div>

          {/* Clean banner link */}
          <div className="p-4 rounded-lg border border-border bg-card flex flex-col sm:flex-row items-center justify-between gap-4 text-xs">
            <div className="flex items-center gap-2.5 text-muted-foreground">
              <Activity className="w-4 h-4 text-foreground" />
              <span className="text-[13.5px]">Ready to analyze a scan or explore with sample files?</span>
            </div>
            <Button
              size="sm"
              onClick={() => navigate("/analysis")}
              className="rounded-md h-8 text-xs font-medium gap-1.5"
            >
              Open New Analysis
              <ArrowRight className="w-3 h-3" />
            </Button>
          </div>

        </div>
      </section>

      {/* ========================================================= */}
      {/* 4. RESTRAINED PRODUCT PREVIEW SECTION */}
      {/* ========================================================= */}
      <section id="product-preview" className="w-full py-16 md:py-20 border-b border-border bg-background">
        <div className="max-w-6xl mx-auto px-4 sm:px-6 lg:px-8 space-y-8">
          
          {/* Header */}
          <div className="space-y-2 max-w-xl">
            <div className="text-xs font-mono uppercase tracking-wider text-muted-foreground">
              Interface Preview
            </div>
            <h2 className="text-2xl sm:text-[28px] font-semibold tracking-tight text-foreground">
              A structured view of model outputs.
            </h2>
            <p className="text-[14.5px] text-muted-foreground leading-relaxed">
              An authentic preview of the application results workspace, showing how predictions, confidence, and visual highlights are organized.
            </p>
          </div>

          {/* Genuine Product Interface Structure (Neutral Preview) */}
          <div className="rounded-xl border border-border bg-card p-6 shadow-xs space-y-6">
            
            {/* Top Workspace Header Bar */}
            <div className="flex flex-col sm:flex-row sm:items-center justify-between pb-4 border-b border-border gap-3 text-xs">
              <div className="flex items-center gap-2.5">
                <span className="font-semibold text-foreground text-sm">Results Workspace</span>
                <span className="text-border">/</span>
                <span className="text-muted-foreground">Layout Preview</span>
              </div>
              <span className="inline-flex items-center px-2 py-0.5 rounded text-[11px] font-medium border border-border bg-secondary/40 text-muted-foreground">
                Neutral UI Sample
              </span>
            </div>

            {/* Grid preview: Two-column layout representing real results */}
            <div className="grid lg:grid-cols-12 gap-6">
              
              {/* Left Column: Prediction, AI Confidence & Explanation (5 cols) */}
              <div className="lg:col-span-5 space-y-4">
                
                {/* 1. Prediction Block */}
                <div className="p-4 rounded-lg bg-background border border-border space-y-2">
                  <div className="flex items-center justify-between text-xs">
                    <span className="text-[11px] font-medium uppercase tracking-wider text-muted-foreground">
                      Prediction
                    </span>
                    <span className="text-[11px] px-2 py-0.5 rounded border border-border bg-secondary/30 text-foreground font-medium">
                      Model Output
                    </span>
                  </div>
                  <h4 className="text-base font-semibold text-foreground pt-0.5">
                    Primary Classification
                  </h4>
                  <p className="text-[13px] text-muted-foreground leading-relaxed">
                    Identifies whether morphological structures align with standard normal baselines or require review.
                  </p>
                </div>

                {/* 2. AI Confidence Block */}
                <div className="p-4 rounded-lg bg-background border border-border space-y-2.5 text-xs">
                  <div className="flex items-center justify-between">
                    <span className="text-[11px] font-medium uppercase tracking-wider text-muted-foreground">
                      AI Confidence
                    </span>
                    <span className="text-[12px] font-mono text-muted-foreground">
                      Certainty Score
                    </span>
                  </div>
                  
                  {/* Calibrated Confidence Metric Representation */}
                  <div className="space-y-1.5 pt-1">
                    <div className="w-full h-2 rounded-full bg-secondary overflow-hidden">
                      <div className="h-full bg-foreground w-3/4 rounded-full" />
                    </div>
                    <div className="flex justify-between text-[11px] text-muted-foreground pt-0.5">
                      <span>Low (0%)</span>
                      <span>Calibrated range</span>
                      <span>High (100%)</span>
                    </div>
                  </div>
                </div>

                {/* 3. Analysis Explanation Block */}
                <div className="p-4 rounded-lg bg-background border border-border space-y-2 text-xs">
                  <span className="text-[11px] font-medium uppercase tracking-wider text-muted-foreground">
                    Analysis Explanation
                  </span>
                  <p className="text-[13px] text-muted-foreground leading-relaxed">
                    Plain-language explanation summarizing verified anatomical planes, model attention areas, and guidance for review.
                  </p>
                </div>
              </div>

              {/* Right Column: Visual Workspace (Viewer with layers) (7 cols) */}
              <div className="lg:col-span-7 rounded-lg border border-border bg-background p-4 space-y-3">
                <div className="flex items-center justify-between pb-2 border-b border-border text-xs">
                  <span className="font-medium text-foreground text-[13px]">AI Highlights &amp; Viewer</span>
                  
                  {/* Layer Tabs */}
                  <div className="flex items-center gap-1 bg-secondary/50 p-0.5 rounded border border-border">
                    <button
                      type="button"
                      onClick={() => setActivePreviewLayer("original")}
                      className={`px-2.5 py-1 rounded text-[11px] font-medium transition-colors ${
                        activePreviewLayer === "original"
                          ? "bg-background text-foreground shadow-xs"
                          : "text-muted-foreground hover:text-foreground"
                      }`}
                    >
                      Original
                    </button>
                    <button
                      type="button"
                      onClick={() => setActivePreviewLayer("highlights")}
                      className={`px-2.5 py-1 rounded text-[11px] font-medium transition-colors flex items-center gap-1 ${
                        activePreviewLayer === "highlights"
                          ? "bg-background text-foreground shadow-xs"
                          : "text-muted-foreground hover:text-foreground"
                      }`}
                    >
                      <Sparkles className="w-3 h-3" />
                      AI Highlights
                    </button>
                    <button
                      type="button"
                      onClick={() => setActivePreviewLayer("region")}
                      className={`px-2.5 py-1 rounded text-[11px] font-medium transition-colors flex items-center gap-1 ${
                        activePreviewLayer === "region"
                          ? "bg-background text-foreground shadow-xs"
                          : "text-muted-foreground hover:text-foreground"
                      }`}
                    >
                      <Layers className="w-3 h-3" />
                      Cardiac Region
                    </button>
                  </div>
                </div>

                {/* Viewport Canvas: Neutral Structural Placeholder */}
                <div className="relative w-full h-[260px] sm:h-[300px] bg-secondary/30 rounded border border-border flex flex-col items-center justify-center p-6 text-center">
                  
                  {activePreviewLayer === "original" && (
                    <div className="space-y-2 max-w-xs">
                      <div className="w-8 h-8 rounded-md border border-border bg-background mx-auto flex items-center justify-center text-muted-foreground">
                        <Upload className="w-4 h-4 stroke-[1.5]" />
                      </div>
                      <h5 className="text-sm font-medium text-foreground">Original Ultrasound Canvas</h5>
                      <p className="text-xs text-muted-foreground leading-relaxed">
                        Displays the full-resolution uploaded ultrasound image or cine video frame without distortion.
                      </p>
                    </div>
                  )}

                  {activePreviewLayer === "highlights" && (
                    <div className="space-y-2 max-w-xs">
                      <div className="w-8 h-8 rounded-md border border-border bg-background mx-auto flex items-center justify-center text-muted-foreground">
                        <Sparkles className="w-4 h-4 stroke-[1.5]" />
                      </div>
                      <h5 className="text-sm font-medium text-foreground">AI Highlights Overlay</h5>
                      <p className="text-xs text-muted-foreground leading-relaxed">
                        Renders the gradient-weighted class activation map (Grad-CAM) showing which acoustic regions influenced the model.
                      </p>
                    </div>
                  )}

                  {activePreviewLayer === "region" && (
                    <div className="space-y-2 max-w-xs">
                      <div className="w-8 h-8 rounded-md border border-border bg-background mx-auto flex items-center justify-center text-muted-foreground">
                        <Layers className="w-4 h-4 stroke-[1.5]" />
                      </div>
                      <h5 className="text-sm font-medium text-foreground">Cardiac Region Localization</h5>
                      <p className="text-xs text-muted-foreground leading-relaxed">
                        Highlights the automated bounding box identifying the verified 4-chamber fetal cardiac anatomy.
                      </p>
                    </div>
                  )}

                  {/* Watermark label */}
                  <div className="absolute bottom-2.5 left-2.5 text-[11px] text-muted-foreground font-mono">
                    LAYER: {activePreviewLayer.toUpperCase()}
                  </div>
                </div>

                <div className="flex items-center justify-between text-[12px] text-muted-foreground pt-1">
                  <span>Pan &amp; zoom supported in active workspace</span>
                  <Link to="/analysis" className="hover:text-foreground font-medium transition-colors">
                    Start live analysis →
                  </Link>
                </div>
              </div>

            </div>

          </div>
        </div>
      </section>

      {/* ========================================================= */}
      {/* 5. FINAL CTA SECTION */}
      {/* ========================================================= */}
      <section className="w-full py-16 md:py-20 border-b border-border bg-background text-center">
        <div className="max-w-xl mx-auto px-4 sm:px-6 lg:px-8 space-y-5">
          <h2 className="text-3xl sm:text-4xl font-semibold tracking-tight text-foreground">
            Ready to explore your ultrasound?
          </h2>
          <p className="text-[15px] sm:text-base text-muted-foreground leading-relaxed">
            Upload an ultrasound image or cardiac video to begin analysis with the research pipeline.
          </p>

          <div className="flex flex-wrap items-center justify-center gap-3 pt-2">
            <Button
              size="lg"
              onClick={() => navigate("/analysis")}
              className="rounded-md h-10 px-5 text-sm font-medium gap-2 shadow-xs"
            >
              Get Started
              <ArrowRight className="w-4 h-4" />
            </Button>
            <Button
              variant="outline"
              size="lg"
              onClick={() => navigate("/guide")}
              className="rounded-md h-10 px-5 text-sm font-medium text-foreground hover:bg-secondary transition-colors"
            >
              Read Documentation
            </Button>
          </div>
        </div>
      </section>

      {/* ========================================================= */}
      {/* 6. LANDING PAGE FOOTER */}
      {/* ========================================================= */}
      <footer className="w-full py-10 bg-background border-t border-border text-xs text-muted-foreground">
        <div className="max-w-6xl mx-auto px-4 sm:px-6 lg:px-8 space-y-6">
          <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4">
            <div className="flex items-center gap-2.5">
              <div className="w-5 h-5 rounded-md bg-foreground text-background flex items-center justify-center">
                <Activity className="w-3 h-3 stroke-[2]" />
              </div>
              <span className="font-semibold text-foreground text-sm tracking-tight">
                FetalSense AI
              </span>
            </div>

            <div className="flex flex-wrap items-center gap-6 text-[13px]">
              <Link to="/analysis" className="hover:text-foreground transition-colors">
                New Analysis
              </Link>
              <Link to="/guide" className="hover:text-foreground transition-colors">
                Learn
              </Link>
              <Link to="/about" className="hover:text-foreground transition-colors">
                About
              </Link>
              <Link to="/settings" className="hover:text-foreground transition-colors">
                Settings
              </Link>
            </div>
          </div>

          <div className="pt-4 border-t border-border flex flex-col sm:flex-row items-center justify-between gap-3 text-center sm:text-left text-[12px]">
            <p>
              © {new Date().getFullYear()} FetalSense AI. Research prototype.
            </p>
            <div className="flex items-center gap-1.5">
              <ShieldAlert className="w-3.5 h-3.5 text-muted-foreground" />
              <span>Outputs are intended for research exploration and are not clinical diagnoses.</span>
            </div>
          </div>
        </div>
      </footer>
    </div>
  )
}
