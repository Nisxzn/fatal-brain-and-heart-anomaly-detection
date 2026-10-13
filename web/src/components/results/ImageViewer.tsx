import { Tabs, TabsList, TabsTrigger, TabsContent } from "@/components/ui/tabs"
import { Sparkles, Image as ImageIcon, Layers, Plus, Minus, RotateCcw } from "lucide-react"
import { TransformWrapper, TransformComponent } from "react-zoom-pan-pinch"

interface ImageViewerProps {
  originalUrl?: string
  aiHighlightsUrl?: string
  cardiacRegionUrl?: string
  isBrain?: boolean
  defaultTab?: "original" | "highlights" | "cardiac"
}

export function ImageViewer({ originalUrl, aiHighlightsUrl, cardiacRegionUrl, isBrain, defaultTab = "original" }: ImageViewerProps) {
  const initialTab = (defaultTab === "highlights" && aiHighlightsUrl) ? "highlights" : "original"

  const renderZoomableImage = (url: string | undefined, altText: string, fallbackIcon: React.ReactNode, fallbackText: string) => {
    if (!url) {
      return (
        <div className="w-full h-[400px] md:h-[500px] bg-[#050505] rounded-2xl border border-border/40 overflow-hidden flex flex-col items-center justify-center text-muted-foreground gap-2 shadow-inner">
          {fallbackIcon}
          <span className="text-xs italic">{fallbackText}</span>
        </div>
      )
    }

    return (
      <div className="w-full h-[400px] md:h-[500px] bg-[#050505] rounded-2xl border border-border/40 overflow-hidden flex items-center justify-center shadow-inner relative group">
        <TransformWrapper
          initialScale={1}
          minScale={0.5}
          maxScale={8}
          centerOnInit={true}
          wheel={{ step: 0.1 }}
        >
          {({ zoomIn, zoomOut, resetTransform }) => (
            <>
              {/* Editor Playground Controls */}
              <div className="absolute top-4 right-4 z-20 flex items-center gap-1.5 bg-black/60 backdrop-blur-md p-1.5 rounded-xl opacity-0 group-hover:opacity-100 transition-opacity border border-white/10 shadow-xl">
                <button
                  onClick={() => zoomOut()}
                  className="p-1.5 hover:bg-white/20 rounded-lg text-white transition-colors"
                  title="Zoom Out"
                >
                  <Minus className="w-4 h-4" />
                </button>
                <button
                  onClick={() => zoomIn()}
                  className="p-1.5 hover:bg-white/20 rounded-lg text-white transition-colors"
                  title="Zoom In"
                >
                  <Plus className="w-4 h-4" />
                </button>
                <div className="w-[1px] h-4 bg-white/20 mx-1" />
                <button
                  onClick={() => resetTransform()}
                  className="p-1.5 hover:bg-white/20 rounded-lg text-white transition-colors"
                  title="Reset Zoom"
                >
                  <RotateCcw className="w-4 h-4" />
                </button>
              </div>

              <TransformComponent 
                wrapperStyle={{ width: "100%", height: "100%" }}
                contentStyle={{ width: "100%", height: "100%", display: "flex", alignItems: "center", justifyContent: "center" }}
                wrapperClass="cursor-grab active:cursor-grabbing"
              >
                <img 
                  src={url} 
                  alt={altText} 
                  draggable={false}
                  className="w-full h-full object-contain block pointer-events-none select-none" 
                />
              </TransformComponent>
            </>
          )}
        </TransformWrapper>
      </div>
    )
  }

  return (
    <div className="w-full relative overflow-hidden bg-gradient-to-br from-card via-card to-secondary/10 border border-border rounded-[22px] shadow-md transition-all duration-300 p-5 md:p-6 ring-1 ring-white/5">
      <Tabs defaultValue={initialTab} className="w-full">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between pb-4 border-b border-border/50 gap-4 mb-5">
          <h2 className="text-base font-bold tracking-tight text-foreground">
            Ultrasound Viewer
          </h2>
          <TabsList className="bg-secondary/50 rounded-[14px] p-1 h-auto border border-border/60">
            <TabsTrigger value="original" className="px-3.5 py-1.5 rounded-[10px] text-xs font-semibold data-[state=active]:bg-card data-[state=active]:shadow-sm data-[state=active]:text-primary transition-all">
              <div className="flex items-center gap-1.5">
                <ImageIcon className="w-3.5 h-3.5" />
                Original
              </div>
            </TabsTrigger>
            <TabsTrigger value="highlights" className="px-3.5 py-1.5 rounded-[10px] text-xs font-semibold data-[state=active]:bg-card data-[state=active]:shadow-sm data-[state=active]:text-primary transition-all">
              <div className="flex items-center gap-1.5">
                <Sparkles className="w-3.5 h-3.5" />
                AI Highlights
              </div>
            </TabsTrigger>
            {!isBrain && (
              <TabsTrigger value="cardiac" className="px-3.5 py-1.5 rounded-[10px] text-xs font-semibold data-[state=active]:bg-card data-[state=active]:shadow-sm data-[state=active]:text-primary transition-all">
                <div className="flex items-center gap-1.5">
                  <Layers className="w-3.5 h-3.5" />
                  Cardiac Region
                </div>
              </TabsTrigger>
            )}
          </TabsList>
        </div>

        <TabsContent value="original" className="mt-0">
          {renderZoomableImage(originalUrl, "Original Ultrasound", <ImageIcon className="w-8 h-8 opacity-20" />, "Original image not available")}
        </TabsContent>

        <TabsContent value="highlights" className="mt-0">
          {renderZoomableImage(aiHighlightsUrl, "AI Highlights", <Sparkles className="w-8 h-8 opacity-20" />, "AI Highlights not available")}
        </TabsContent>

        {!isBrain && (
          <TabsContent value="cardiac" className="mt-0">
            {renderZoomableImage(cardiacRegionUrl, "Cardiac Region", <Layers className="w-8 h-8 opacity-20" />, "Cardiac Region not available")}
          </TabsContent>
        )}
      </Tabs>
    </div>
  )
}
