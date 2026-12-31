# Unified Mentor Project Submission Checklist

This repository is pre-configured and ready for GitHub, Streamlit Community Cloud deployment, and final form submission. Every required submission field requires a valid **`https://`** URL.

---

## Step 1 — Push Repository to GitHub (`Github Repository Link *`)

1. Create a new **public** repository on GitHub (e.g., `uac-care-load-forecasting`). Do **not** initialize with a README or `.gitignore` (this folder already has them).
2. Set your Git author identity (one-time if not already set) and push the committed `main` branch from this folder:
   ```powershell
   git config user.name "Your Name"
   git config user.email "your-email@example.com"
   git commit --amend --reset-author --no-edit
   git remote add origin https://github.com/<YOUR_USERNAME>/<YOUR_REPO>.git
   git push -u origin main
   ```
3. **Form Field 1 (`Github Repository Link`):**
   `https://github.com/<YOUR_USERNAME>/<YOUR_REPO>`

---

## Step 2 — Research Paper Link (`Research paper link *`)

Your publication-ready research paper is already committed at `deliverables/Research_Paper.pdf` (alongside `deliverables/Research_Paper.md`).
- **Option A (Direct GitHub PDF link):**
  `https://github.com/<YOUR_USERNAME>/<YOUR_REPO>/blob/main/deliverables/Research_Paper.pdf`
- **Option B (Google Drive):** Upload `deliverables/Research_Paper.pdf` to Google Drive -> Share -> **Anyone with the link** -> copy link (`https://drive.google.com/file/d/...`).

---

## Step 3 — Deploy Live Streamlit App (`Deployed project link *`)

The repo includes `.streamlit/config.toml`, `requirements.txt`, `app.py`, and precomputed `artifacts/` so cold startup takes under 2 seconds.
1. Go to [https://share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
2. Click **Create app** -> **Deploy a public app from GitHub**.
3. Select:
   - **Repository:** `<YOUR_USERNAME>/<YOUR_REPO>`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. Click **Deploy**.
5. **Form Field 3 (`Deployed project link`):**
   `https://<your-app-name>.streamlit.app`

---

## Step 4 — Project Explanation Video Link (`Project Explanation Video Link *`)

- **Ready-to-upload MP4:** `deliverables/Project_Explanation_Video.mp4` (narrated walkthrough video generated with charts, KPIs, and architecture overview), **OR** record your own live browser demo following `deliverables/Project_Walkthrough_Script.md`.
- Upload the `.mp4` to **YouTube** (Visibility: *Unlisted* or *Public*) or **Google Drive** (*Anyone with the link*).
- **Form Field 4 (`Project Explanation Video Link`):** Paste the resulting `https://...` URL.

---

## Step 5 — Internship Experience & Feedback Video Link (`Internship Experience & Feedback Video Link *`)

- Record a 60–90 second personal video following `deliverables/Internship_Feedback_Script.md` (customizing `[Your Name]` and your own reflections).
- Upload to **YouTube** (*Unlisted*) or **Google Drive** (*Anyone with the link*).
- **Form Field 5 (`Internship Experience & Feedback Video Link`):** Paste the resulting `https://...` URL.
