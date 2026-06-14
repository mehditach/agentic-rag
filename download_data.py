import urllib.request
import ssl
import os

# Désactiver la vérification SSL
ctx = ssl.create_default_context()
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE

os.makedirs("data", exist_ok=True)

pdfs = {
    "attention_is_all_you_need.pdf": "https://arxiv.org/pdf/1706.03762",
    "rag_paper.pdf": "https://arxiv.org/pdf/2005.11401",
    "react_paper.pdf": "https://arxiv.org/pdf/2210.03629",
}

for filename, url in pdfs.items():
    path = f"data/{filename}"
    if not os.path.exists(path):
        print(f"⬇️ Téléchargement de {filename}...")
        opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=ctx))
        opener.addheaders = [("User-Agent", "Mozilla/5.0")]
        with opener.open(url) as response:
            with open(path, "wb") as f:
                f.write(response.read())
        print(f"✅ {filename} téléchargé")
    else:
        print(f"✅ {filename} déjà présent")

print("\n✅ Tous les PDFs sont prêts dans data/")