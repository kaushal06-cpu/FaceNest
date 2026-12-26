import { publicAssetUrl } from '../utils/assetUrl';

export type TrackCategory = 'Calm' | 'Warm' | 'Upbeat' | 'Cinematic' | 'Retro' | 'Celebration';

export interface RoyaltyFreeTrack {
  id: string;
  title: string;
  category: TrackCategory;
  mood: string;
  tags: string[];
  durationSeconds: number;
  assetPath: string;
  licenseName: string;
  licenseUrl: string;
  attribution: string;
}

const CC0_NAME = 'CC0 1.0 (Public Domain)';
const CC0_URL = 'https://creativecommons.org/publicdomain/zero/1.0/';
const CC0_NOTE =
  'Original synthesized instrumental loop created for FaceNest — free for personal and commercial use, no attribution required.';

export const TRACK_CATEGORIES: Array<'All' | TrackCategory> = [
  'All',
  'Calm',
  'Warm',
  'Upbeat',
  'Cinematic',
  'Retro',
  'Celebration',
];

export const ROYALTY_FREE_TRACKS: RoyaltyFreeTrack[] = [
  {
    id: 'warm_paper_morning',
    title: 'Warm Paper Morning',
    category: 'Calm',
    mood: 'Calm ambient pad & soft arpeggio',
    tags: ['ambient', 'morning', 'soft', 'slideshow'],
    durationSeconds: 20,
    assetPath: 'audio/warm_paper_morning.mp3',
    licenseName: CC0_NAME,
    licenseUrl: CC0_URL,
    attribution: CC0_NOTE,
  },
  {
    id: 'quiet_courtyard',
    title: 'Quiet Courtyard',
    category: 'Warm',
    mood: 'Gentle plucked melody & warm bass',
    tags: ['acoustic', 'gentle', 'garden', 'family'],
    durationSeconds: 20,
    assetPath: 'audio/quiet_courtyard.mp3',
    licenseName: CC0_NAME,
    licenseUrl: CC0_URL,
    attribution: CC0_NOTE,
  },
  {
    id: 'sunlit_reel',
    title: 'Sunlit Reel',
    category: 'Upbeat',
    mood: 'Bright upbeat chord progression',
    tags: ['bright', 'travel', 'summer', 'happy'],
    durationSeconds: 20,
    assetPath: 'audio/sunlit_reel.mp3',
    licenseName: CC0_NAME,
    licenseUrl: CC0_URL,
    attribution: CC0_NOTE,
  },
  {
    id: 'soft_horizon',
    title: 'Soft Horizon',
    category: 'Calm',
    mood: 'Airy G-major swell for peaceful galleries',
    tags: ['peaceful', 'sky', 'nature', 'pad'],
    durationSeconds: 16,
    assetPath: 'audio/soft_horizon.mp3',
    licenseName: CC0_NAME,
    licenseUrl: CC0_URL,
    attribution: CC0_NOTE,
  },
  {
    id: 'golden_hour_drive',
    title: 'Golden Hour Drive',
    category: 'Upbeat',
    mood: 'Rhythmic warm pulse for road trips & sunsets',
    tags: ['roadtrip', 'sunset', 'pulse', 'travel'],
    durationSeconds: 16,
    assetPath: 'audio/golden_hour_drive.mp3',
    licenseName: CC0_NAME,
    licenseUrl: CC0_URL,
    attribution: CC0_NOTE,
  },
  {
    id: 'rainy_notebook_lofi',
    title: 'Rainy Notebook (Lo-fi)',
    category: 'Calm',
    mood: 'Mellow lo-fi keys for cozy photo diaries',
    tags: ['lofi', 'cozy', 'rain', 'study'],
    durationSeconds: 16,
    assetPath: 'audio/rainy_notebook_lofi.mp3',
    licenseName: CC0_NAME,
    licenseUrl: CC0_URL,
    attribution: CC0_NOTE,
  },
  {
    id: 'candlelight_piano',
    title: 'Candlelight Piano',
    category: 'Warm',
    mood: 'Intimate C-major bell piano cadence',
    tags: ['piano', 'evening', 'wedding', 'memories'],
    durationSeconds: 16,
    assetPath: 'audio/candlelight_piano.mp3',
    licenseName: CC0_NAME,
    licenseUrl: CC0_URL,
    attribution: CC0_NOTE,
  },
  {
    id: 'coastal_breeze',
    title: 'Coastal Breeze',
    category: 'Calm',
    mood: 'Slow drifting chords inspired by ocean air',
    tags: ['beach', 'vacation', 'drift', 'relaxing'],
    durationSeconds: 16,
    assetPath: 'audio/coastal_breeze.mp3',
    licenseName: CC0_NAME,
    licenseUrl: CC0_URL,
    attribution: CC0_NOTE,
  },
  {
    id: 'weekend_postcard',
    title: 'Weekend Postcard',
    category: 'Upbeat',
    mood: 'Light bouncy pluck for trips & highlights',
    tags: ['fun', 'weekend', 'friends', 'light'],
    durationSeconds: 16,
    assetPath: 'audio/weekend_postcard.mp3',
    licenseName: CC0_NAME,
    licenseUrl: CC0_URL,
    attribution: CC0_NOTE,
  },
  {
    id: 'cinematic_atlas',
    title: 'Cinematic Atlas',
    category: 'Cinematic',
    mood: 'Deep low drone & wide harmonic shimmer',
    tags: ['epic', 'documentary', 'wide', 'story'],
    durationSeconds: 16,
    assetPath: 'audio/cinematic_atlas.mp3',
    licenseName: CC0_NAME,
    licenseUrl: CC0_URL,
    attribution: CC0_NOTE,
  },
  {
    id: 'paper_lanterns',
    title: 'Paper Lanterns',
    category: 'Celebration',
    mood: 'Sparkling triple-step chimes for events',
    tags: ['festival', 'lights', 'party', 'sparkle'],
    durationSeconds: 16,
    assetPath: 'audio/paper_lanterns.mp3',
    licenseName: CC0_NAME,
    licenseUrl: CC0_URL,
    attribution: CC0_NOTE,
  },
  {
    id: 'retro_polaroid',
    title: 'Retro Polaroid',
    category: 'Retro',
    mood: 'Nostalgic warm analog synth pulse',
    tags: ['vintage', 'nostalgic', 'synth', 'film'],
    durationSeconds: 16,
    assetPath: 'audio/retro_polaroid.mp3',
    licenseName: CC0_NAME,
    licenseUrl: CC0_URL,
    attribution: CC0_NOTE,
  },
  {
    id: 'garden_vows',
    title: 'Garden Vows',
    category: 'Warm',
    mood: 'Romantic gentle bells in B-major',
    tags: ['wedding', 'anniversary', 'romantic', 'slow'],
    durationSeconds: 16,
    assetPath: 'audio/garden_vows.mp3',
    licenseName: CC0_NAME,
    licenseUrl: CC0_URL,
    attribution: CC0_NOTE,
  },
  {
    id: 'midnight_train',
    title: 'Midnight Train',
    category: 'Cinematic',
    mood: 'Steady hypnotic pulse for night city reels',
    tags: ['night', 'city', 'drive', 'moody'],
    durationSeconds: 16,
    assetPath: 'audio/midnight_train.mp3',
    licenseName: CC0_NAME,
    licenseUrl: CC0_URL,
    attribution: CC0_NOTE,
  },
  {
    id: 'family_table',
    title: 'Family Table',
    category: 'Celebration',
    mood: 'Cheerful rolling trio for birthdays & gatherings',
    tags: ['birthday', 'family', 'reunion', 'cheerful'],
    durationSeconds: 16,
    assetPath: 'audio/family_table.mp3',
    licenseName: CC0_NAME,
    licenseUrl: CC0_URL,
    attribution: CC0_NOTE,
  },
  {
    id: 'morning_tea_strings',
    title: 'Morning Tea Strings',
    category: 'Calm',
    mood: 'Warm layered strings for slow morning slideshows',
    tags: ['strings', 'morning', 'calm', 'home'],
    durationSeconds: 16,
    assetPath: 'audio/morning_tea_strings.mp3',
    licenseName: CC0_NAME,
    licenseUrl: CC0_URL,
    attribution: CC0_NOTE,
  },
  {
    id: 'autumn_letters',
    title: 'Autumn Letters',
    category: 'Warm',
    mood: 'Soft mellow keys for family archives & memories',
    tags: ['autumn', 'keys', 'warm', 'letters'],
    durationSeconds: 16,
    assetPath: 'audio/autumn_letters.mp3',
    licenseName: CC0_NAME,
    licenseUrl: CC0_URL,
    attribution: CC0_NOTE,
  },
  {
    id: 'rooftop_confetti',
    title: 'Rooftop Confetti',
    category: 'Celebration',
    mood: 'Lively bright chimes for parties & milestones',
    tags: ['party', 'confetti', 'bright', 'celebration'],
    durationSeconds: 16,
    assetPath: 'audio/rooftop_confetti.mp3',
    licenseName: CC0_NAME,
    licenseUrl: CC0_URL,
    attribution: CC0_NOTE,
  },
  {
    id: 'tape_deck_memories',
    title: 'Tape Deck Memories',
    category: 'Retro',
    mood: 'Soft analog cassette chords for throwback reels',
    tags: ['retro', 'cassette', 'throwback', 'analog'],
    durationSeconds: 16,
    assetPath: 'audio/tape_deck_memories.mp3',
    licenseName: CC0_NAME,
    licenseUrl: CC0_URL,
    attribution: CC0_NOTE,
  },
  {
    id: 'wide_open_valley',
    title: 'Wide Open Valley',
    category: 'Cinematic',
    mood: 'Expansive low swell & airy overtones for travel',
    tags: ['landscape', 'cinematic', 'mountains', 'wide'],
    durationSeconds: 16,
    assetPath: 'audio/wide_open_valley.mp3',
    licenseName: CC0_NAME,
    licenseUrl: CC0_URL,
    attribution: CC0_NOTE,
  },
  {
    id: 'birthday_sparkler',
    title: 'Birthday Sparkler',
    category: 'Celebration',
    mood: 'Upbeat sparkly pluck loop for joyful highlights',
    tags: ['birthday', 'sparkler', 'happy', 'upbeat'],
    durationSeconds: 16,
    assetPath: 'audio/birthday_sparkler.mp3',
    licenseName: CC0_NAME,
    licenseUrl: CC0_URL,
    attribution: CC0_NOTE,
  },
];

export function filterRoyaltyFreeTracks(
  query: string,
  category: 'All' | TrackCategory = 'All'
): RoyaltyFreeTrack[] {
  const q = query.trim().toLowerCase();
  return ROYALTY_FREE_TRACKS.filter((t) => {
    if (category !== 'All' && t.category !== category) return false;
    if (!q) return true;
    return (
      t.title.toLowerCase().includes(q) ||
      t.mood.toLowerCase().includes(q) ||
      t.category.toLowerCase().includes(q) ||
      t.tags.some((tag) => tag.toLowerCase().includes(q))
    );
  });
}

export async function loadRoyaltyFreeTrackAsFile(track: RoyaltyFreeTrack): Promise<File> {
  const url = publicAssetUrl(track.assetPath);
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`Could not load track "${track.title}".`);
  const blob = await resp.blob();
  return new File([blob], `${track.id}.mp3`, { type: 'audio/mpeg' });
}
