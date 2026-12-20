"""Utilitaires de téléchargement de poids YOLO personnalisés."""

import logging
# RegEX
import re
from pathlib import Path
from typing import Optional
from urllib.parse import unquote, urlparse

from huggingface_hub import hf_hub_download

LOGGER = logging.getLogger(__name__)

# Format attendu : https://huggingface.co/<user>/<repo>/resolve/<rev>/<fichier>
_MOTIF_URL_HF = re.compile(
	r"^/(?P<repo_id>[^/]+/[^/]+)/(?:resolve|blob)/"
	r"(?P<revision>[^/]+)/(?P<filename>.+)$"
)


def dowload_model_hf(
		url: str,
		destination_folder: str | Path,
		filename: Optional[str] = None,
		token: Optional[str] = None,
		force: bool = False,
) -> Path:
	"""Télécharge un fichier de poids depuis le Hub et le sauvegarde en local.

	Seul le téléchargement est effectué : aucun modèle n'est chargé et
	aucune inférence n'est réalisée.

	Args:
		url: Lien statique du fichier de poids sur le Hub, par exemple
			"https://huggingface.co/user/repo/resolve/main/best.pt".
		destination_folder: Dossier dans lequel sauvegarder les poids.
			Il est créé s'il n'existe pas.
		filename: Nom final du fichier sauvegardé. Si None, le nom
			d'origine du fichier sur le Hub est conservé.
		token: Jeton d'accès HF, nécessaire pour un dépôt privé.
		force: Si True, remplace le fichier local s'il existe déjà.

	Returns:
		Le chemin local du fichier de poids téléchargé.

	Raises:
		ValueError: Si l'URL ne correspond pas à un lien de fichier du Hub.
		FileExistsError: Si le fichier existe déjà et que `ecraser` vaut
			False.
	"""
	url_path = unquote(urlparse(url).path)
	check_validity = _MOTIF_URL_HF.match(url_path)
	if check_validity is None:
		raise ValueError(
			f"URL invalide, format attendu "
			f"'https://huggingface.co/<user>/<repo>/resolve/<rev>/<fichier>' "
			f": {url}"
		)

	file = Path(destination_folder)
	file.mkdir(parents=True, exist_ok=True)

	base_name = Path(check_validity["filename"]).name
	final_path = file / (filename or base_name)

	# On évite un téléchargement inutile si le fichier est déjà présent.
	if final_path.exists() and not force:
		raise FileExistsError(f"Le fichier existe déjà : {final_path}")

	# Téléchargement direct dans le dossier cible (sans lien symbolique).
	download_path = Path(
		hf_hub_download(
			repo_id=check_validity["repo_id"],
			filename=check_validity["filename"],
			revision=check_validity["revision"],
			token=token,
			local_dir=file,
			force_download=force,
		)
	)

	# Renommage éventuel et mise à plat si le fichier était dans un sous-dossier.
	if download_path != final_path:
		download_path.replace(final_path)

	LOGGER.info("Les modèles qui ")
	return final_path


def download_all_models(
		models: dict,
		destination_folder: str,
		token: Optional[str] = None,
		force: bool = False) -> dict[str, Path]:
	r"""Télécharge une liste de modèles depuis huggingface.

	Args:
		models: la liste des modèles à télécharger sous la forme : \
		 {"nom" : {url : "URL", "name" :"name"}}
		destination_folder: Dossier dans lequel sauvegarder les poids.
		Il est créé s'il n'existe pas.
		token: Jeton d'accès HF, nécessaire pour un dépôt privé.
		force: Si True, remplace le fichier local s'il existe déjà.
	"""
	models_path = {}

	for key in models.keys():
		models_path[models[key]["name"]] = dowload_model_hf(
			url=models[key]["url"],
			destination_folder=destination_folder,
			token=token,
			force=force,
		)

	return models_path
