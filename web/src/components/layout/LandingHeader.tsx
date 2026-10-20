import { useState } from "react"
import { Link, useNavigate, useLocation } from "react-router-dom"
import { Activity, ArrowRight, Menu, X, Moon, Sun } from "lucide-react"
import { Button } from "@/components/ui/button"
import { useTheme } from "@/components/theme-provider"

export function LandingHeader() {
  const navigate = useNavigate()
  const location = useLocation()
  const { theme, setTheme } = useTheme()
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false)

  const scrollToSection = (id: string) => {
    setMobileMenuOpen(false)
    if (location.pathname !== "/" && location.pathname !== "/dashboard") {
      navigate(`/#${id}`)
      return
    }
    const elem = document.getElementById(id)
    if (elem) {
      elem.scrollIntoView({ behavior: "smooth" })
    }
  }

  return (
    <header className="sticky top-0 z-50 w-full border-b border-border/80 bg-background/80 backdrop-blur-md transition-colors">
      <div className="max-w-7xl mx-auto flex h-16 items-center justify-between px-4 sm:px-6 lg:px-8">
        {/* Brand */}
        <Link to="/" className="flex items-center gap-3 group">
          <div className="w-8 h-8 rounded-lg bg-foreground text-background flex items-center justify-center transition-transform group-hover:scale-105 shadow-xs">
            <Activity className="w-4.5 h-4.5 stroke-[2.2]" />
          </div>
          <span className="font-bold text-base sm:text-[17px] tracking-tight text-foreground">
            FetalSense AI
          </span>
        </Link>

        {/* Desktop Navigation */}
        <nav className="hidden md:flex items-center gap-8 text-[15px] font-medium text-muted-foreground">
          <button
            type="button"
            onClick={() => scrollToSection("features")}
            className="hover:text-foreground transition-colors cursor-pointer"
          >
            Product
          </button>
          <button
            type="button"
            onClick={() => scrollToSection("how-it-works")}
            className="hover:text-foreground transition-colors cursor-pointer"
          >
            How It Works
          </button>
          <button
            type="button"
            onClick={() => scrollToSection("product-preview")}
            className="hover:text-foreground transition-colors cursor-pointer"
          >
            Interface
          </button>
          <Link
            to="/about"
            className="hover:text-foreground transition-colors"
          >
            About
          </Link>
          <Link
            to="/guide"
            className="hover:text-foreground transition-colors"
          >
            Learn
          </Link>
        </nav>

        {/* Actions */}
        <div className="flex items-center gap-2.5">
          {/* Theme Toggle */}
          <Button
            variant="ghost"
            size="icon"
            onClick={() => setTheme(theme === "light" ? "dark" : "light")}
            className="w-9 h-9 text-muted-foreground hover:text-foreground rounded-lg transition-colors cursor-pointer"
            aria-label="Toggle theme"
          >
            {theme === "light" ? <Moon className="h-4 w-4" /> : <Sun className="h-4 w-4" />}
          </Button>

          {/* Primary CTA */}
          <Button
            size="sm"
            onClick={() => navigate("/analysis")}
            className="h-9 sm:h-10 px-4 sm:px-5 text-sm font-medium rounded-lg gap-2 shadow-xs hover:opacity-95 transition-all cursor-pointer"
          >
            <span>Get Started</span>
            <ArrowRight className="w-4 h-4" />
          </Button>

          {/* Mobile menu toggle */}
          <button
            type="button"
            onClick={() => setMobileMenuOpen(!mobileMenuOpen)}
            className="md:hidden w-9 h-9 flex items-center justify-center rounded-lg text-muted-foreground hover:text-foreground hover:bg-secondary transition-colors cursor-pointer"
            aria-label="Toggle mobile menu"
          >
            {mobileMenuOpen ? <X className="h-4 w-4" /> : <Menu className="h-4 w-4" />}
          </button>
        </div>
      </div>

      {/* Mobile Drawer */}
      {mobileMenuOpen && (
        <div className="md:hidden border-b border-border bg-background px-4 py-4 space-y-3">
          <nav className="flex flex-col gap-2 text-sm font-medium">
            <button
              type="button"
              onClick={() => scrollToSection("features")}
              className="text-left py-1.5 text-muted-foreground hover:text-foreground transition-colors"
            >
              Product
            </button>
            <button
              type="button"
              onClick={() => scrollToSection("how-it-works")}
              className="text-left py-1.5 text-muted-foreground hover:text-foreground transition-colors"
            >
              How It Works
            </button>
            <button
              type="button"
              onClick={() => scrollToSection("product-preview")}
              className="text-left py-1.5 text-muted-foreground hover:text-foreground transition-colors"
            >
              Interface
            </button>
            <Link
              to="/about"
              onClick={() => setMobileMenuOpen(false)}
              className="py-1.5 text-muted-foreground hover:text-foreground transition-colors"
            >
              About
            </Link>
            <Link
              to="/guide"
              onClick={() => setMobileMenuOpen(false)}
              className="py-1.5 text-muted-foreground hover:text-foreground transition-colors"
            >
              Learn
            </Link>
          </nav>
        </div>
      )}
    </header>
  )
}
