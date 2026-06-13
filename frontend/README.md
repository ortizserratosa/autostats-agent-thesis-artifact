# Frontend Demo Status

The `frontend/` directory contains the React/Vite local demo used to inspect AutoStats-Agent workflow outputs.

This frontend is included only as a local thesis inspection surface. It is not production-ready, not multi-user, and not a deployed service. It depends on the FastAPI backend, local configuration, and the same workflow/report paths used by the research prototype.

## Install and Build

```bash
cd frontend
npm ci
npm run build
```

## Development Server

```bash
cd frontend
npm run dev
```

The frontend assumes the backend is available separately and that the Python workflow environment is configured. Ollama, Chroma, and hosted provider credentials may be needed depending on the selected workflow path.
