/**
 * Tiny offline fallback landmark index (~3 KB) used ONLY if all upstream geocoders
 * (Photon + Nominatim) are unreachable or rate-limited during a viral traffic spike.
 */
export const OFFLINE_LANDMARKS = [
  { title: 'Big Ben', subtitle: 'Westminster, London, UK', lat: 51.5007292, lon: -0.1246254 },
  { title: 'London', subtitle: 'United Kingdom', lat: 51.5074, lon: -0.1278 },
  { title: 'Edinburgh Castle', subtitle: 'Edinburgh, Scotland, UK', lat: 55.9486, lon: -3.1999 },
  { title: 'Stonehenge', subtitle: 'Wiltshire, England, UK', lat: 51.1789, lon: -1.8262 },
  { title: 'Ben Nevis', subtitle: 'Scottish Highlands, UK', lat: 56.7969, lon: -5.0036 },
  { title: 'Snowdon (Yr Wyddfa)', subtitle: 'Eryri, Wales, UK', lat: 53.0685, lon: -4.0763 },
  { title: 'Lake District', subtitle: 'Cumbria, England, UK', lat: 54.4609, lon: -3.0886 },
  { title: 'Dublin', subtitle: 'Ireland', lat: 53.3498, lon: -6.2603 },
  { title: 'Eiffel Tower', subtitle: 'Paris, France', lat: 48.8583701, lon: 2.2944813 },
  { title: 'Paris', subtitle: 'France', lat: 48.8566, lon: 2.3522 },
  { title: 'Amsterdam', subtitle: 'Netherlands', lat: 52.3676, lon: 4.9041 },
  { title: 'Berlin', subtitle: 'Germany', lat: 52.52, lon: 13.405 },
  { title: 'Rome', subtitle: 'Italy', lat: 41.9028, lon: 12.4964 },
  { title: 'Colosseum', subtitle: 'Rome, Italy', lat: 41.8902, lon: 12.4922 },
  { title: 'Madrid', subtitle: 'Spain', lat: 40.4168, lon: -3.7038 },
  { title: 'Barcelona', subtitle: 'Spain', lat: 41.3874, lon: 2.1686 },
  { title: 'Zurich', subtitle: 'Switzerland', lat: 47.3769, lon: 8.5417 },
  { title: 'Reykjavik', subtitle: 'Iceland', lat: 64.1466, lon: -21.9426 },
  { title: 'New York City', subtitle: 'New York, USA', lat: 40.7128, lon: -74.006 },
  { title: 'Times Square', subtitle: 'Manhattan, New York, USA', lat: 40.758, lon: -73.9855 },
  { title: 'Central Park', subtitle: 'Manhattan, New York, USA', lat: 40.7829, lon: -73.9654 },
  { title: 'San Francisco', subtitle: 'California, USA', lat: 37.7749, lon: -122.4194 },
  { title: 'Golden Gate Bridge', subtitle: 'San Francisco, USA', lat: 37.8199, lon: -122.4783 },
  { title: 'Yosemite Valley', subtitle: 'California, USA', lat: 37.7456, lon: -119.5936 },
  { title: 'Grand Canyon', subtitle: 'Arizona, USA', lat: 36.1069, lon: -112.1129 },
  { title: 'Los Angeles', subtitle: 'California, USA', lat: 34.0522, lon: -118.2437 },
  { title: 'Chicago', subtitle: 'Illinois, USA', lat: 41.8781, lon: -87.6298 },
  { title: 'Toronto', subtitle: 'Ontario, Canada', lat: 43.6532, lon: -79.3832 },
  { title: 'Vancouver', subtitle: 'British Columbia, Canada', lat: 49.2827, lon: -123.1207 },
  { title: 'Banff National Park', subtitle: 'Alberta, Canada', lat: 51.4968, lon: -115.9281 },
  { title: 'Tokyo', subtitle: 'Japan', lat: 35.6762, lon: 139.6503 },
  { title: 'Shibuya Crossing', subtitle: 'Tokyo, Japan', lat: 35.659482, lon: 139.700559 },
  { title: 'Mount Fuji', subtitle: 'Honshu, Japan', lat: 35.3606, lon: 138.7274 },
  { title: 'Sydney', subtitle: 'New South Wales, Australia', lat: -33.8688, lon: 151.2093 },
  { title: 'Sydney Opera House', subtitle: 'Sydney, Australia', lat: -33.8567844, lon: 151.2152967 },
  { title: 'Melbourne', subtitle: 'Victoria, Australia', lat: -37.8136, lon: 144.9631 },
  { title: 'Uluru', subtitle: 'Northern Territory, Australia', lat: -25.3444, lon: 131.0369 },
  { title: 'Auckland', subtitle: 'New Zealand', lat: -36.8509, lon: 174.7645 },
  { title: 'Singapore', subtitle: 'Singapore', lat: 1.3521, lon: 103.8198 },
  { title: 'Mumbai', subtitle: 'India', lat: 19.076, lon: 72.8777 },
  { title: 'Cape Town', subtitle: 'South Africa', lat: -33.9249, lon: 18.4241 },
  { title: 'Rio de Janeiro', subtitle: 'Brazil', lat: -22.9068, lon: -43.1729 },
  { title: 'Machu Picchu', subtitle: 'Cusco, Peru', lat: -13.1631, lon: -72.545 },
];

export function searchOfflineLandmarks(query) {
  const q = String(query || '').toLowerCase().trim();
  if (!q) return [];
  return OFFLINE_LANDMARKS.filter(
    (p) => p.title.toLowerCase().includes(q) || p.subtitle.toLowerCase().includes(q)
  ).slice(0, 6);
}
