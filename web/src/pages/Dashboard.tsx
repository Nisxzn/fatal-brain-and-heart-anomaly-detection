import { Link, useNavigate } from "react-router-dom"
import { motion } from "framer-motion"
import { Button } from "@/components/ui/button"
import { 
  Heart, 
  Brain, 
  Plus,
  ChevronRight
} from "lucide-react"

export function Dashboard() {
  const navigate = useNavigate()

  return (
    <div className="flex flex-col max-w-5xl mx-auto pb-12">
      {/* Header Section */}
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-6 mb-12">
        <div className="space-y-2">
          <h1 className="text-3xl md:text-4xl font-bold tracking-tight">Good morning 👋</h1>
          <p className="text-muted-foreground text-lg">
            Analyze fetal ultrasound images and cardiac videos with AI-assisted insights.
          </p>
        </div>
        <Button asChild size="lg" className="rounded-xl px-6 shrink-0 shadow-sm hover:-translate-y-0.5 transition-transform">
          <Link to="/analysis">
            <Plus className="w-5 h-5 mr-2" />
            New Analysis
          </Link>
        </Button>
      </div>

      {/* Main Feature Cards */}
      <div className="grid md:grid-cols-2 gap-6 mb-16">
        <motion.div 
          whileHover={{ y: -2 }}
          className="group relative flex flex-col p-6 sm:p-8 bg-card border border-border rounded-2xl shadow-sm hover:shadow-md transition-all cursor-pointer overflow-hidden"
          onClick={() => navigate('/analysis?mode=heart')}
        >
          <div className="absolute -right-12 -top-12 w-48 h-48 bg-primary/5 rounded-full blur-3xl group-hover:bg-primary/10 transition-colors" />
          <div className="w-12 h-12 rounded-xl bg-primary/10 text-primary flex items-center justify-center mb-6 shadow-sm">
            <Heart className="w-6 h-6" />
          </div>
          <h2 className="text-xl font-semibold mb-2">Heart Analysis</h2>
          <p className="text-muted-foreground mb-8">
            Analyze fetal cardiac ultrasound images and videos.
          </p>
          <div className="mt-auto flex items-center text-sm font-semibold text-primary">
            Start Analysis
            <ChevronRight className="w-4 h-4 ml-1 group-hover:translate-x-1 transition-transform" />
          </div>
        </motion.div>

        <motion.div 
          whileHover={{ y: -2 }}
          className="group relative flex flex-col p-6 sm:p-8 bg-card border border-border rounded-2xl shadow-sm hover:shadow-md transition-all cursor-pointer overflow-hidden"
          onClick={() => navigate('/analysis?mode=brain')}
        >
          <div className="absolute -right-12 -top-12 w-48 h-48 bg-ai/5 rounded-full blur-3xl group-hover:bg-ai/10 transition-colors" />
          <div className="w-12 h-12 rounded-xl bg-ai/10 text-ai flex items-center justify-center mb-6 shadow-sm">
            <Brain className="w-6 h-6" />
          </div>
          <h2 className="text-xl font-semibold mb-2">Brain Analysis</h2>
          <p className="text-muted-foreground mb-8">
            Analyze fetal brain ultrasound images with anatomical insights.
          </p>
          <div className="mt-auto flex items-center text-sm font-semibold text-ai">
            Start Analysis
            <ChevronRight className="w-4 h-4 ml-1 group-hover:translate-x-1 transition-transform" />
          </div>
        </motion.div>
      </div>
    </div>
  )
}
