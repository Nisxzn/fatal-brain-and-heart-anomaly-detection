import { motion } from "framer-motion"
import { Link } from "react-router-dom"
import { 
  BookOpen, 
  Heart, 
  Brain, 
  Film, 
  Sparkles,
  Info,
  ShieldAlert,
  Image as ImageIcon,
  Activity,
  ChevronRight
} from "lucide-react"

export function Guide() {
  return (
    <motion.div 
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      className="max-w-5xl mx-auto px-6 py-10 space-y-16 pb-24"
    >
      {/* Hero Section */}
      <section className="text-center max-w-2xl mx-auto space-y-4">
        <div className="w-16 h-16 bg-primary/10 text-primary rounded-2xl flex items-center justify-center mx-auto mb-6 shadow-sm">
          <BookOpen className="w-8 h-8" />
        </div>
        <h1 className="text-4xl md:text-5xl font-extrabold tracking-tight text-foreground">
          Understand Your Ultrasound
        </h1>
        <p className="text-xl text-muted-foreground leading-relaxed">
          Learn how FetalSense AI assists in understanding ultrasound analysis, and how to get the most accurate results.
        </p>
      </section>

      {/* Learning Cards Grid */}
      <section>
        <div className="grid md:grid-cols-2 gap-6">
          <Link to="/analysis?mode=heart">
            <motion.div whileHover={{ y: -2 }} className="group p-6 bg-card border border-border rounded-2xl shadow-sm hover:shadow-md transition-all h-full flex flex-col">
              <div className="w-10 h-10 bg-primary/10 text-primary rounded-xl flex items-center justify-center mb-4">
                <Heart className="w-5 h-5" />
              </div>
              <h3 className="text-lg font-bold mb-2">Fetal Heart Ultrasound</h3>
              <p className="text-muted-foreground text-sm leading-relaxed mb-4 flex-grow">
                Our cardiac models focus on standard view planes (e.g., the 4-chamber view) to assess structural normality and potential congenital heart defects.
              </p>
              <div className="text-primary text-sm font-semibold flex items-center mt-auto">
                Try Heart Analysis <ChevronRight className="w-4 h-4 ml-1 group-hover:translate-x-1 transition-transform" />
              </div>
            </motion.div>
          </Link>

          <Link to="/analysis?mode=brain">
            <motion.div whileHover={{ y: -2 }} className="group p-6 bg-card border border-border rounded-2xl shadow-sm hover:shadow-md transition-all h-full flex flex-col">
              <div className="w-10 h-10 bg-ai/10 text-ai rounded-xl flex items-center justify-center mb-4">
                <Brain className="w-5 h-5" />
              </div>
              <h3 className="text-lg font-bold mb-2">Fetal Brain Ultrasound</h3>
              <p className="text-muted-foreground text-sm leading-relaxed mb-4 flex-grow">
                Brain analysis automatically classifies standard anatomical planes (Trans-thalamic, Trans-ventricular) and evaluates structural development.
              </p>
              <div className="text-ai text-sm font-semibold flex items-center mt-auto">
                Try Brain Analysis <ChevronRight className="w-4 h-4 ml-1 group-hover:translate-x-1 transition-transform" />
              </div>
            </motion.div>
          </Link>

          <Link to="/analysis?mode=video">
            <motion.div whileHover={{ y: -2 }} className="group p-6 bg-card border border-border rounded-2xl shadow-sm hover:shadow-md transition-all h-full flex flex-col">
              <div className="w-10 h-10 bg-emerald-500/10 text-emerald-500 rounded-xl flex items-center justify-center mb-4">
                <Film className="w-5 h-5" />
              </div>
              <h3 className="text-lg font-bold mb-2">Cardiac Video</h3>
              <p className="text-muted-foreground text-sm leading-relaxed mb-4 flex-grow">
                Video analysis processes continuous cine sequences over the cardiac cycle, aggregating probabilities across multiple frames for robust insight.
              </p>
              <div className="text-emerald-500 text-sm font-semibold flex items-center mt-auto">
                Try Video Analysis <ChevronRight className="w-4 h-4 ml-1 group-hover:translate-x-1 transition-transform" />
              </div>
            </motion.div>
          </Link>

          <motion.div whileHover={{ y: -2 }} className="group p-6 bg-card border border-border rounded-2xl shadow-sm hover:shadow-md transition-all h-full flex flex-col cursor-default">
            <div className="w-10 h-10 bg-purple-500/10 text-purple-500 rounded-xl flex items-center justify-center mb-4">
              <Sparkles className="w-5 h-5" />
            </div>
            <h3 className="text-lg font-bold mb-2">Understanding AI Highlights</h3>
            <p className="text-muted-foreground text-sm leading-relaxed mb-4 flex-grow">
              The AI overlay (Grad-CAM) illuminates regions the model focused on. It acts as a visual guide to the model's 'attention', not a clinical diagnosis.
            </p>
          </motion.div>
        </div>
      </section>

      <div className="grid md:grid-cols-2 gap-12">
        {/* Getting Better Results */}
        <section className="space-y-6">
          <h2 className="text-2xl font-bold tracking-tight border-b border-border pb-4">Getting Better Results</h2>
          <div className="space-y-4">
            <div className="flex gap-4 p-4 bg-secondary/30 rounded-xl border border-border/50">
              <ImageIcon className="w-6 h-6 text-primary shrink-0 mt-0.5" />
              <div>
                <h4 className="font-semibold mb-1">Use Clear Images</h4>
                <p className="text-sm text-muted-foreground">Upload standard views without excessive noise, text overlays, or measurement calipers covering the anatomy.</p>
              </div>
            </div>
            <div className="flex gap-4 p-4 bg-secondary/30 rounded-xl border border-border/50">
              <Film className="w-6 h-6 text-emerald-500 shrink-0 mt-0.5" />
              <div>
                <h4 className="font-semibold mb-1">Upload Clear Cine Sequences</h4>
                <p className="text-sm text-muted-foreground">For cardiac videos, provide an uninterrupted clip showing at least one full cardiac cycle.</p>
              </div>
            </div>
            <div className="flex gap-4 p-4 bg-secondary/30 rounded-xl border border-border/50">
              <Info className="w-6 h-6 text-purple-500 shrink-0 mt-0.5" />
              <div>
                <h4 className="font-semibold mb-1">Interpret Cautiously</h4>
                <p className="text-sm text-muted-foreground">AI highlights are for interpretability. High confidence does not replace the judgment of a trained sonographer.</p>
              </div>
            </div>
          </div>
        </section>

        {/* Understanding Your Results */}
        <section className="space-y-6">
          <h2 className="text-2xl font-bold tracking-tight border-b border-border pb-4">Understanding Your Results</h2>
          <ul className="space-y-6">
            <li className="flex items-start gap-3">
              <div className="w-1.5 h-1.5 rounded-full bg-primary mt-2 shrink-0" />
              <div>
                <span className="font-bold block mb-0.5">Prediction</span>
                <span className="text-sm text-muted-foreground">The model's primary classification (e.g., Normal vs Abnormal).</span>
              </div>
            </li>
            <li className="flex items-start gap-3">
              <div className="w-1.5 h-1.5 rounded-full bg-primary mt-2 shrink-0" />
              <div>
                <span className="font-bold block mb-0.5">Confidence</span>
                <span className="text-sm text-muted-foreground">The statistical certainty of the model's prediction, expressed as a percentage.</span>
              </div>
            </li>
            <li className="flex items-start gap-3">
              <div className="w-1.5 h-1.5 rounded-full bg-primary mt-2 shrink-0" />
              <div>
                <span className="font-bold block mb-0.5">AI Highlights</span>
                <span className="text-sm text-muted-foreground">Visual overlays indicating which pixels were most influential in generating the result.</span>
              </div>
            </li>
            <li className="flex items-start gap-3">
              <div className="w-1.5 h-1.5 rounded-full bg-primary mt-2 shrink-0" />
              <div>
                <span className="font-bold block mb-0.5">Cardiac Region</span>
                <span className="text-sm text-muted-foreground">A specialized bounding mask focusing the analysis strictly on the fetal heart.</span>
              </div>
            </li>
            <li className="flex items-start gap-3">
              <div className="w-1.5 h-1.5 rounded-full bg-primary mt-2 shrink-0" />
              <div>
                <span className="font-bold block mb-0.5">Frame Analysis</span>
                <span className="text-sm text-muted-foreground">For videos, the AI breaks down the prediction frame-by-frame on a timeline.</span>
              </div>
            </li>
          </ul>
        </section>
      </div>

      {/* AI Highlights Explained */}
      <section className="p-8 bg-card border border-border rounded-3xl shadow-sm">
        <div className="flex flex-col md:flex-row gap-8 items-center">
          <div className="flex-1 space-y-4">
            <h2 className="text-2xl font-bold tracking-tight">AI Highlights Explained</h2>
            <p className="text-muted-foreground leading-relaxed">
              FetalSense AI uses Explainable AI (XAI) techniques to build trust in its predictions. 
              The highlighted regions (often shown as heatmaps) represent the areas that most strongly influenced the model's final prediction.
            </p>
            <p className="text-sm font-semibold text-primary">
              These highlights are strictly for interpretability. They do not represent a definitive anatomical localization or a clinical diagnosis.
            </p>
          </div>
          <div className="w-full md:w-1/3 aspect-square bg-secondary/50 rounded-2xl flex items-center justify-center border border-border overflow-hidden relative group">
            {/* Native CSS representation of a heatmap overlay instead of external image placeholder */}
            <div className="absolute inset-0 bg-gradient-to-br from-secondary via-background to-secondary" />
            <div className="absolute inset-0 bg-gradient-to-tr from-primary/20 via-transparent to-red-500/30 mix-blend-multiply dark:mix-blend-screen" />
            <div className="absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 w-28 h-28 bg-red-500/30 rounded-full blur-2xl" />
            <div className="absolute top-1/3 left-1/3 w-16 h-16 bg-yellow-500/30 rounded-full blur-xl" />
            
            <div className="relative z-10 flex flex-col items-center gap-3">
              <div className="w-12 h-12 bg-background/80 backdrop-blur-sm rounded-xl flex items-center justify-center border border-border shadow-sm">
                <Activity className="w-6 h-6 text-primary" />
              </div>
              <span className="text-xs font-bold uppercase tracking-wider text-foreground/80 bg-background/50 backdrop-blur-md px-3 py-1 rounded-full border border-border/50">
                AI Focus Map
              </span>
            </div>
          </div>
        </div>
      </section>

      {/* Important Notice */}
      <section className="bg-amber-500/10 border border-amber-500/20 rounded-2xl p-6 flex gap-4">
        <ShieldAlert className="w-6 h-6 text-amber-600 shrink-0 mt-0.5" />
        <div>
          <h4 className="font-bold text-amber-900 dark:text-amber-300 mb-1">Important Notice</h4>
          <p className="text-sm text-amber-800/90 dark:text-amber-200/90 leading-relaxed">
            FetalSense AI is a research prototype. Its outputs—including predictions, probabilities, and highlights—are provided for educational and interpretability purposes only. They have not been cleared by regulatory authorities and do not constitute a clinically validated diagnosis.
          </p>
        </div>
      </section>

    </motion.div>
  )
}
