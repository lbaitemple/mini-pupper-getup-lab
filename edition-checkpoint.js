const editions=['classic','webgpu'];
function checkEdition(edition){if(!editions.includes(edition))throw Error('Unknown lab edition');}
export function checkpointPayload(payload,edition){checkEdition(edition);return {...payload,labEdition:edition};}
export function checkpointFilename(edition,architecture,updates){checkEdition(edition);if(!['small','large'].includes(architecture))throw Error('Unknown network architecture');return `mini-pupper-${edition}-${architecture}-u${Math.max(0,Number.isSafeInteger(updates)?updates:0)}-checkpoint.json`;}
export function readEditionCheckpoint(payload,edition){checkEdition(edition);if(!payload||typeof payload!=='object'||Array.isArray(payload))throw Error('Invalid checkpoint');if(Object.hasOwn(payload,'labEdition')&&payload.labEdition!==edition)throw Error(`This checkpoint belongs to ${payload.labEdition}; open its matching tab instead.`);return payload;}
