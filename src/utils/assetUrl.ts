/**
 * Resolves a public/ asset URL safely on both localhost root ("/")
 * and subpath deployments such as GitHub Pages ("/FaceNest/").
 */
export function publicAssetUrl(relPath: string): string {
  const base = import.meta.env.BASE_URL || '/';
  const normalizedBase = base.endsWith('/') ? base : `${base}/`;
  const cleanRel = relPath.replace(/^\/+/, '');
  return `${normalizedBase}${cleanRel}`;
}
