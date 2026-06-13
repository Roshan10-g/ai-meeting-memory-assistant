/** @type {import('next').NextConfig} */
const nextConfig = {
  typescript: {
    ignoreBuildErrors: true,
  },
  images: {
    unoptimized: true,
  },
  async rewrites() {
    return [
      { source: "/meetings/:path*", destination: "http://localhost:8000/meetings/:path*" },
      { source: "/upload",          destination: "http://localhost:8000/upload" },
      { source: "/ask",             destination: "http://localhost:8000/ask" },
      { source: "/auth/:path*",     destination: "http://localhost:8000/auth/:path*" },
      { source: "/audio/:path*",    destination: "http://localhost:8000/audio/:path*" },
    ]
  },
}

export default nextConfig