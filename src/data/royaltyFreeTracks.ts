import { publicAssetUrl } from '../utils/assetUrl';

export interface RoyaltyFreeTrack {
  id: string;
  title: string;
  mood: string;
  durationSeconds: number;
  assetPath: string;
  licenseName: string;
  licenseUrl: string;
  attribution: string;
}

export const ROYALTY_FREE_TRACKS: RoyaltyFreeTrack[] = [
  {
    id: 'warm_paper_morning',
    title: 'Warm Paper Morning',
    mood: 'Calm ambient pad & soft arpeggio',
    durationSeconds: 20,
    assetPath: 'audio/warm_paper_morning.mp3',
    licenseName: 'CC0 1.0 (Public Domain)',
    licenseUrl: 'https://creativecommons.org/publicdomain/zero/1.0/',
    attribution: 'Original synthesized loop created for FaceNest — free for personal and commercial use, no attribution required.',
  },
  {
    id: 'quiet_courtyard',
    title: 'Quiet Courtyard',
    mood: 'Gentle plucked melody & warm bass',
    durationSeconds: 20,
    assetPath: 'audio/quiet_courtyard.mp3',
    licenseName: 'CC0 1.0 (Public Domain)',
    licenseUrl: 'https://creativecommons.org/publicdomain/zero/1.0/',
    attribution: 'Original synthesized loop created for FaceNest — free for personal and commercial use, no attribution required.',
  },
  {
    id: 'sunlit_reel',
    title: 'Sunlit Reel',
    mood: 'Bright upbeat chord progression',
    durationSeconds: 20,
    assetPath: 'audio/sunlit_reel.mp3',
    licenseName: 'CC0 1.0 (Public Domain)',
    licenseUrl: 'https://creativecommons.org/publicdomain/zero/1.0/',
    attribution: 'Original synthesized loop created for FaceNest — free for personal and commercial use, no attribution required.',
  },
];

export async function loadRoyaltyFreeTrackAsFile(track: RoyaltyFreeTrack): Promise<File> {
  const url = publicAssetUrl(track.assetPath);
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`Could not load track "${track.title}".`);
  const blob = await resp.blob();
  return new File([blob], `${track.id}.mp3`, { type: 'audio/mpeg' });
}
