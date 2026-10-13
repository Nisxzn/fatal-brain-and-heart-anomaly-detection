import { useState } from "react"
import { motion } from "framer-motion"
import { 
  Palette, 
  Sparkles, 
  Eye, 
  Accessibility, 
  ShieldCheck, 
  Info, 
  Trash2, 
  RotateCcw, 
  Sun, 
  Moon, 
  Monitor, 
  ExternalLink
} from "lucide-react"
import { Button } from "@/components/ui/button"
import { Switch } from "@/components/ui/switch"
import { useSettings } from "@/context/settings-context"
import { toast } from "sonner"
import { Link } from "react-router-dom"
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
  AlertDialogTrigger,
} from "@/components/ui/alert-dialog"

export function Settings() {
  const { settings, updateSetting, resetSettings, clearTemporaryData } = useSettings()
  const [resetDialogOpen, setResetDialogOpen] = useState(false)

  const handleResetConfirm = () => {
    resetSettings()
    setResetDialogOpen(false)
    toast.success("All preferences reset to default values")
  }

  const handleClearCache = () => {
    clearTemporaryData()
    toast.success("Temporary session data and local cache cleared")
  }

  return (
    <motion.div 
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.3 }}
      className="max-w-4xl mx-auto px-4 sm:px-6 py-8 pb-24 space-y-10"
    >
      {/* Header */}
      <div className="space-y-2 border-b border-border pb-6">
        <h1 className="text-3xl font-bold tracking-tight text-foreground">
          Settings
        </h1>
        <p className="text-muted-foreground text-sm sm:text-base">
          Configure your personal workspace preferences, analysis defaults, and interface behavior.
        </p>
      </div>

      <div className="space-y-8">
        {/* ========================================================= */}
        {/* 1. APPEARANCE */}
        {/* ========================================================= */}
        <section className="bg-card border border-border rounded-2xl p-6 sm:p-7 shadow-sm space-y-6">
          <div className="flex items-center gap-3 pb-4 border-b border-border/70">
            <div className="w-9 h-9 rounded-xl bg-primary/10 text-primary flex items-center justify-center">
              <Palette className="w-5 h-5" />
            </div>
            <div>
              <h2 className="text-lg font-bold text-foreground">Appearance</h2>
              <p className="text-xs text-muted-foreground">Customize application theme, layout density, and motion effects.</p>
            </div>
          </div>

          <div className="space-y-6">
            {/* Theme */}
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
              <div>
                <label className="text-sm font-semibold text-foreground block">Theme</label>
                <p className="text-xs text-muted-foreground">Select your preferred color scheme across the application.</p>
              </div>
              <div className="inline-flex p-1 bg-secondary rounded-xl border border-border/70 shrink-0">
                <button
                  type="button"
                  onClick={() => {
                    updateSetting("theme", "light")
                    toast.success("Light theme applied")
                  }}
                  className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold transition-all ${
                    settings.theme === "light"
                      ? "bg-card text-foreground shadow-sm"
                      : "text-muted-foreground hover:text-foreground"
                  }`}
                >
                  <Sun className="w-3.5 h-3.5" />
                  Light
                </button>
                <button
                  type="button"
                  onClick={() => {
                    updateSetting("theme", "dark")
                    toast.success("Dark theme applied")
                  }}
                  className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold transition-all ${
                    settings.theme === "dark"
                      ? "bg-card text-foreground shadow-sm"
                      : "text-muted-foreground hover:text-foreground"
                  }`}
                >
                  <Moon className="w-3.5 h-3.5" />
                  Dark
                </button>
                <button
                  type="button"
                  onClick={() => {
                    updateSetting("theme", "system")
                    toast.success("System theme applied")
                  }}
                  className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold transition-all ${
                    settings.theme === "system"
                      ? "bg-card text-foreground shadow-sm"
                      : "text-muted-foreground hover:text-foreground"
                  }`}
                >
                  <Monitor className="w-3.5 h-3.5" />
                  System
                </button>
              </div>
            </div>

            {/* Interface Density */}
            <div className="pt-4 border-t border-border/50 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
              <div>
                <label className="text-sm font-semibold text-foreground block">Interface Density</label>
                <p className="text-xs text-muted-foreground">Adjust spacing and padding throughout workspace views.</p>
              </div>
              <div className="inline-flex p-1 bg-secondary rounded-xl border border-border/70 shrink-0">
                <button
                  type="button"
                  onClick={() => {
                    updateSetting("density", "comfortable")
                    toast.success("Comfortable density enabled")
                  }}
                  className={`px-3.5 py-1.5 rounded-lg text-xs font-semibold transition-all ${
                    settings.density === "comfortable"
                      ? "bg-card text-foreground shadow-sm"
                      : "text-muted-foreground hover:text-foreground"
                  }`}
                >
                  Comfortable
                </button>
                <button
                  type="button"
                  onClick={() => {
                    updateSetting("density", "compact")
                    toast.success("Compact density enabled")
                  }}
                  className={`px-3.5 py-1.5 rounded-lg text-xs font-semibold transition-all ${
                    settings.density === "compact"
                      ? "bg-card text-foreground shadow-sm"
                      : "text-muted-foreground hover:text-foreground"
                  }`}
                >
                  Compact
                </button>
              </div>
            </div>

            {/* Reduce Animations */}
            <div className="pt-4 border-t border-border/50 flex items-center justify-between gap-4">
              <div className="pr-4">
                <label htmlFor="reduce-animations-switch" className="text-sm font-semibold text-foreground block">
                  Reduce Animations
                </label>
                <p className="text-xs text-muted-foreground">
                  Minimize motion, smooth transitions, and decorative animations.
                </p>
              </div>
              <Switch
                id="reduce-animations-switch"
                checked={settings.reduceAnimations}
                onCheckedChange={(checked) => {
                  updateSetting("reduceAnimations", checked)
                  toast.success(checked ? "Animations reduced" : "Full animations restored")
                }}
              />
            </div>
          </div>
        </section>

        {/* ========================================================= */}
        {/* 2. ANALYSIS PREFERENCES */}
        {/* ========================================================= */}
        <section className="bg-card border border-border rounded-2xl p-6 sm:p-7 shadow-sm space-y-6">
          <div className="flex items-center gap-3 pb-4 border-b border-border/70">
            <div className="w-9 h-9 rounded-xl bg-ai/10 text-ai flex items-center justify-center">
              <Sparkles className="w-5 h-5" />
            </div>
            <div>
              <h2 className="text-lg font-bold text-foreground">Analysis Preferences</h2>
              <p className="text-xs text-muted-foreground">Configure default scan parameters and automated processing options.</p>
            </div>
          </div>

          <div className="space-y-6">
            {/* Default Analysis Mode */}
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
              <div>
                <label className="text-sm font-semibold text-foreground block">Default Analysis Mode</label>
                <p className="text-xs text-muted-foreground">Pre-select target anatomical pipeline on the New Analysis page.</p>
              </div>
              <div className="inline-flex p-1 bg-secondary rounded-xl border border-border/70 shrink-0">
                <button
                  type="button"
                  onClick={() => {
                    updateSetting("defaultAnalysisMode", "auto")
                    toast.success("Default mode set to Auto Detect")
                  }}
                  className={`px-3 py-1.5 rounded-lg text-xs font-semibold transition-all ${
                    settings.defaultAnalysisMode === "auto"
                      ? "bg-card text-foreground shadow-sm"
                      : "text-muted-foreground hover:text-foreground"
                  }`}
                >
                  Auto Detect
                </button>
                <button
                  type="button"
                  onClick={() => {
                    updateSetting("defaultAnalysisMode", "heart")
                    toast.success("Default mode set to Heart")
                  }}
                  className={`px-3 py-1.5 rounded-lg text-xs font-semibold transition-all ${
                    settings.defaultAnalysisMode === "heart"
                      ? "bg-card text-foreground shadow-sm"
                      : "text-muted-foreground hover:text-foreground"
                  }`}
                >
                  Heart
                </button>
                <button
                  type="button"
                  onClick={() => {
                    updateSetting("defaultAnalysisMode", "brain")
                    toast.success("Default mode set to Brain")
                  }}
                  className={`px-3 py-1.5 rounded-lg text-xs font-semibold transition-all ${
                    settings.defaultAnalysisMode === "brain"
                      ? "bg-card text-foreground shadow-sm"
                      : "text-muted-foreground hover:text-foreground"
                  }`}
                >
                  Brain
                </button>
              </div>
            </div>

            {/* Auto Start Analysis After Upload */}
            <div className="pt-4 border-t border-border/50 flex items-center justify-between gap-4">
              <div className="pr-4">
                <label htmlFor="auto-start-switch" className="text-sm font-semibold text-foreground block">
                  Auto Start Analysis After Upload
                </label>
                <p className="text-xs text-muted-foreground">
                  Automatically start neural network analysis as soon as a valid ultrasound file is selected.
                </p>
              </div>
              <Switch
                id="auto-start-switch"
                checked={settings.autoStartAnalysis}
                onCheckedChange={(checked) => {
                  updateSetting("autoStartAnalysis", checked)
                  toast.success(checked ? "Auto-start analysis enabled" : "Manual analysis start required")
                }}
              />
            </div>
          </div>
        </section>

        {/* ========================================================= */}
        {/* 3. RESULTS PREFERENCES */}
        {/* ========================================================= */}
        <section className="bg-card border border-border rounded-2xl p-6 sm:p-7 shadow-sm space-y-6">
          <div className="flex items-center gap-3 pb-4 border-b border-border/70">
            <div className="w-9 h-9 rounded-xl bg-purple-500/10 text-purple-500 flex items-center justify-center">
              <Eye className="w-5 h-5" />
            </div>
            <div>
              <h2 className="text-lg font-bold text-foreground">Results Preferences</h2>
              <p className="text-xs text-muted-foreground">Tailor your default result card presentation and visualization layers.</p>
            </div>
          </div>

          <div className="space-y-6">
            {/* Default Result View */}
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
              <div>
                <label className="text-sm font-semibold text-foreground block">Default Result View</label>
                <p className="text-xs text-muted-foreground">Select whether results open in concise summary mode or full deep-dive mode.</p>
              </div>
              <div className="inline-flex p-1 bg-secondary rounded-xl border border-border/70 shrink-0">
                <button
                  type="button"
                  onClick={() => {
                    updateSetting("defaultResultView", "summary")
                    toast.success("Default result view set to Summary")
                  }}
                  className={`px-3.5 py-1.5 rounded-lg text-xs font-semibold transition-all ${
                    settings.defaultResultView === "summary"
                      ? "bg-card text-foreground shadow-sm"
                      : "text-muted-foreground hover:text-foreground"
                  }`}
                >
                  Summary
                </button>
                <button
                  type="button"
                  onClick={() => {
                    updateSetting("defaultResultView", "detailed")
                    toast.success("Default result view set to Detailed")
                  }}
                  className={`px-3.5 py-1.5 rounded-lg text-xs font-semibold transition-all ${
                    settings.defaultResultView === "detailed"
                      ? "bg-card text-foreground shadow-sm"
                      : "text-muted-foreground hover:text-foreground"
                  }`}
                >
                  Detailed
                </button>
              </div>
            </div>

            {/* Show AI Highlights Automatically */}
            <div className="pt-4 border-t border-border/50 flex items-center justify-between gap-4">
              <div className="pr-4">
                <label htmlFor="ai-highlights-switch" className="text-sm font-semibold text-foreground block">
                  Show AI Highlights Automatically
                </label>
                <p className="text-xs text-muted-foreground">
                  Default the ultrasound viewer directly to explainability attention overlays when available.
                </p>
              </div>
              <Switch
                id="ai-highlights-switch"
                checked={settings.showAiHighlightsAutomatically}
                onCheckedChange={(checked) => {
                  updateSetting("showAiHighlightsAutomatically", checked)
                  toast.success(checked ? "AI Highlights set as default viewer layer" : "Original scan set as default viewer layer")
                }}
              />
            </div>

            {/* Show Probability Distribution */}
            <div className="pt-4 border-t border-border/50 flex items-center justify-between gap-4">
              <div className="pr-4">
                <label htmlFor="probability-dist-switch" className="text-sm font-semibold text-foreground block">
                  Show Probability Distribution
                </label>
                <p className="text-xs text-muted-foreground">
                  Display comparative statistical distribution bars on primary diagnosis cards.
                </p>
              </div>
              <Switch
                id="probability-dist-switch"
                checked={settings.showProbabilityDistribution}
                onCheckedChange={(checked) => {
                  updateSetting("showProbabilityDistribution", checked)
                  toast.success(checked ? "Probability distribution displayed" : "Probability distribution hidden")
                }}
              />
            </div>
          </div>
        </section>

        {/* ========================================================= */}
        {/* 4. ACCESSIBILITY */}
        {/* ========================================================= */}
        <section className="bg-card border border-border rounded-2xl p-6 sm:p-7 shadow-sm space-y-6">
          <div className="flex items-center gap-3 pb-4 border-b border-border/70">
            <div className="w-9 h-9 rounded-xl bg-emerald-500/10 text-emerald-500 flex items-center justify-center">
              <Accessibility className="w-5 h-5" />
            </div>
            <div>
              <h2 className="text-lg font-bold text-foreground">Accessibility</h2>
              <p className="text-xs text-muted-foreground">Enhance readability, contrast, and visual comfort across all devices.</p>
            </div>
          </div>

          <div className="space-y-6">
            {/* Larger Text */}
            <div className="flex items-center justify-between gap-4">
              <div className="pr-4">
                <label htmlFor="larger-text-switch" className="text-sm font-semibold text-foreground block">
                  Larger Text
                </label>
                <p className="text-xs text-muted-foreground">
                  Scale readable application typography up by 12.5% for enhanced readability.
                </p>
              </div>
              <Switch
                id="larger-text-switch"
                checked={settings.largerText}
                onCheckedChange={(checked) => {
                  updateSetting("largerText", checked)
                  toast.success(checked ? "Larger text scale enabled" : "Standard text scale restored")
                }}
              />
            </div>

            {/* High Contrast */}
            <div className="pt-4 border-t border-border/50 flex items-center justify-between gap-4">
              <div className="pr-4">
                <label htmlFor="high-contrast-switch" className="text-sm font-semibold text-foreground block">
                  High Contrast
                </label>
                <p className="text-xs text-muted-foreground">
                  Strengthen border boundaries, card definition, and text contrast.
                </p>
              </div>
              <Switch
                id="high-contrast-switch"
                checked={settings.highContrast}
                onCheckedChange={(checked) => {
                  updateSetting("highContrast", checked)
                  toast.success(checked ? "High contrast mode enabled" : "Standard contrast mode restored")
                }}
              />
            </div>

            {/* Reduce Motion */}
            <div className="pt-4 border-t border-border/50 flex items-center justify-between gap-4">
              <div className="pr-4">
                <label htmlFor="reduce-motion-switch" className="text-sm font-semibold text-foreground block">
                  Reduce Motion
                </label>
                <p className="text-xs text-muted-foreground">
                  Reduce page sliding, modal scale transitions, and hover motion.
                </p>
              </div>
              <Switch
                id="reduce-motion-switch"
                checked={settings.reduceMotion}
                onCheckedChange={(checked) => {
                  updateSetting("reduceMotion", checked)
                  toast.success(checked ? "Interface motion minimized" : "Interface motion restored")
                }}
              />
            </div>
          </div>
        </section>

        {/* ========================================================= */}
        {/* 5. PRIVACY & DATA */}
        {/* ========================================================= */}
        <section className="bg-card border border-border rounded-2xl p-6 sm:p-7 shadow-sm space-y-6">
          <div className="flex items-center gap-3 pb-4 border-b border-border/70">
            <div className="w-9 h-9 rounded-xl bg-amber-500/10 text-amber-500 flex items-center justify-center">
              <ShieldCheck className="w-5 h-5" />
            </div>
            <div>
              <h2 className="text-lg font-bold text-foreground">Privacy & Data</h2>
              <p className="text-xs text-muted-foreground">Manage locally stored data, browser cache, and configuration defaults.</p>
            </div>
          </div>

          <div className="space-y-6">
            <div className="p-4 bg-secondary/40 border border-border/60 rounded-xl space-y-1">
              <p className="text-xs font-semibold text-foreground">Client-Side Storage Policy</p>
              <p className="text-xs text-muted-foreground leading-relaxed">
                FetalSense AI stores application preferences and temporary image blob references strictly within your browser's local storage and session memory. No cross-site analytics, personal identifiers, or persistent tracking cookies are recorded.
              </p>
            </div>

            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 pt-2">
              <div>
                <span className="text-sm font-semibold text-foreground block">Clear Temporary Data</span>
                <p className="text-xs text-muted-foreground">
                  Remove temporary session files, cached uploaded scan previews, and active object memory.
                </p>
              </div>
              <Button 
                variant="outline" 
                size="sm" 
                onClick={handleClearCache}
                className="shrink-0 rounded-xl gap-2 font-medium"
              >
                <Trash2 className="w-3.5 h-3.5 text-muted-foreground" />
                Clear Cache
              </Button>
            </div>

            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 pt-4 border-t border-border/50">
              <div>
                <span className="text-sm font-semibold text-foreground block">Reset Application Preferences</span>
                <p className="text-xs text-muted-foreground">
                  Restore all FetalSense AI configurations and appearance toggles to initial defaults.
                </p>
              </div>

              <AlertDialog open={resetDialogOpen} onOpenChange={setResetDialogOpen}>
                <AlertDialogTrigger asChild>
                  <Button 
                    variant="outline" 
                    size="sm"
                    className="shrink-0 rounded-xl gap-2 font-medium text-destructive hover:text-destructive hover:bg-destructive/10 border-destructive/30"
                  >
                    <RotateCcw className="w-3.5 h-3.5" />
                    Reset Preferences
                  </Button>
                </AlertDialogTrigger>
                <AlertDialogContent className="rounded-2xl">
                  <AlertDialogHeader>
                    <AlertDialogTitle>Reset all settings to default?</AlertDialogTitle>
                    <AlertDialogDescription>
                      This will restore all appearance, analysis, results, and accessibility options to their factory settings. This action cannot be undone.
                    </AlertDialogDescription>
                  </AlertDialogHeader>
                  <AlertDialogFooter>
                    <AlertDialogCancel className="rounded-xl">Cancel</AlertDialogCancel>
                    <AlertDialogAction 
                      onClick={handleResetConfirm}
                      className="bg-destructive hover:bg-destructive/90 text-destructive-foreground rounded-xl"
                    >
                      Reset Settings
                    </AlertDialogAction>
                  </AlertDialogFooter>
                </AlertDialogContent>
              </AlertDialog>
            </div>
          </div>
        </section>

        {/* ========================================================= */}
        {/* 6. ABOUT */}
        {/* ========================================================= */}
        <section className="bg-card border border-border rounded-2xl p-6 sm:p-7 shadow-sm space-y-6">
          <div className="flex items-center gap-3 pb-4 border-b border-border/70">
            <div className="w-9 h-9 rounded-xl bg-blue-500/10 text-blue-500 flex items-center justify-center">
              <Info className="w-5 h-5" />
            </div>
            <div>
              <h2 className="text-lg font-bold text-foreground">About</h2>
              <p className="text-xs text-muted-foreground">Application release details and regulatory notice.</p>
            </div>
          </div>

          <div className="space-y-4">
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <div className="p-4 rounded-xl bg-secondary/30 border border-border/50">
                <span className="text-xs font-semibold text-muted-foreground block mb-1">Product</span>
                <span className="text-sm font-bold text-foreground">FetalSense AI</span>
              </div>
              <div className="p-4 rounded-xl bg-secondary/30 border border-border/50">
                <span className="text-xs font-semibold text-muted-foreground block mb-1">Build Version</span>
                <span className="text-sm font-mono font-bold text-foreground">v1.0.0-beta</span>
              </div>
            </div>

            <div className="p-4 bg-amber-500/10 border border-amber-500/20 rounded-xl space-y-1">
              <span className="text-xs font-bold text-amber-900 dark:text-amber-300 block">Research Prototype Notice</span>
              <p className="text-xs text-amber-800/90 dark:text-amber-200/90 leading-relaxed">
                FetalSense AI is an investigational clinical decision-support research system. Its algorithmic outputs and heatmaps are not cleared by medical regulatory bodies and do not constitute clinically validated diagnostic findings.
              </p>
            </div>

            <div className="pt-2 flex justify-end">
              <Button asChild variant="outline" size="sm" className="rounded-xl gap-2 text-xs font-semibold">
                <Link to="/guide">
                  Documentation & Guide
                  <ExternalLink className="w-3.5 h-3.5" />
                </Link>
              </Button>
            </div>
          </div>
        </section>
      </div>
    </motion.div>
  )
}
