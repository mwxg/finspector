# Finspector

Finspector is an end-to-end financial fraud detection platform combining cybersecurity, finance, and machine learning to identify fraudulent transactions and suspicious behavioral patterns. Built with a Next.js frontend and Python backend, the application will compare multiple fraud detection models, visualize financial risk, and provide interactive transaction investigation capabilities. Currently under development, with future plans for real-time transaction monitoring, explainable AI, and security event correlation.

## Backend setup

With uv installed, run this command from the repository root to install the backend and its development dependencies from the lockfile.

```powershell
uv run --project backend --locked --extra dev pytest backend/tests
```
