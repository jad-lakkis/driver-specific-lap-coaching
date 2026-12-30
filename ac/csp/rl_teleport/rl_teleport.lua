-- RL Teleport (CSP Lua app). The runner's start placement:
--   1. physics.setCarPosition(0, pos, dir): car placed at a saved spot, aligned on the road
--   2. physics.setCarVelocity(0, v): car released already moving along its heading
--   3. the file channel: an outside program writes request.txt, this app teleports and writes ack.txt
-- v0.4: clean start. Before every requested teleport the car state is reset
-- (physics.resetCarState: tyre dirt from earlier off-tracks), the fuel is put back to what it was, and the teleport
-- follows two frames later so the reset cannot override the placement. The ack carries the tyre dirt before the
-- reset; 0.3 s after the teleport the dirt is read again and appended to clean_log.txt.
-- v0.5: optional ERS log, OFF unless the file ers_log_on.txt exists in this app folder
-- (checked once a second, so it can be switched on and off while the game runs). When on, 25 times a second one line of
-- ERS / powertrain state goes to ers_log_<app start time>_<chunk>.txt (a new chunk every 20 s, saved every 2 s); every teleport adds a
-- line "TELEPORT <request id>". Fields the CSP version does not have are written as nil. Nothing else changes.
-- Every CSP call is wrapped in pcall; failures are shown in the window instead of failing silently.

local saved = nil            -- {pos = vec3, dir = vec3}
local status = 'ready: drive somewhere, press "Save spot"'
local lastRequest = nil
local pollAccum = 0
local handled = 0
local dir = __dirname or '.'
local requestFile = dir .. '/request.txt'
local ackFile = dir .. '/ack.txt'
local savedFile = dir .. '/saved.txt'
local cleanLog = dir .. '/clean_log.txt'
local pending = nil          -- a request waiting for its teleport (after the car-state reset)
local checks = {}            -- {id, t}: dirt read back after the teleport

-- ERS log (v0.5)
local ersFlag = dir .. '/ers_log_on.txt'
local ersOn, ersFlagCheck, ersAccum = false, -1, 0
local ersBuf, ersChunk, ersChunkStart, ersLastSave = {}, 0, nil, 0
local ersStamp = (function() local ok, t = pcall(os.time); return ok and t or 0 end)()
local ERS_FIELDS = {'speedKmh', 'gas', 'brake', 'gear', 'rpm', 'splinePosition', 'lapCount', 'isInPitlane', 'isInPit',
  'kersPresent', 'kersCharge', 'kersInput', 'kersCurrentKJ', 'kersMaxKJ', 'kersLoad', 'kersButtonPressed', 'kersCharging',
  'mgukDelivery', 'mgukRecovery', 'mguhChargingBatteries', 'drivetrainTorque', 'drivetrainPower', 'turboBoost'}

local function ersRead(car, k)
  local ok, v = pcall(function() return car[k] end)
  if not ok or v == nil then return 'nil' end
  if type(v) == 'number' then return string.format('%.6g', v) end
  return tostring(v)
end

local function ersSave()
  if #ersBuf == 0 then return end
  local name = string.format('%s/ers_log_%d_%03d.txt', dir, ersStamp, ersChunk)
  local header = 'clock ' .. table.concat(ERS_FIELDS, ' ') .. '\n'
  local ok, err = pcall(io.save, name, header .. table.concat(ersBuf, '\n') .. '\n')
  if not ok then status = 'ERS log io.save FAILED: ' .. tostring(err) end
end

local function ersMark(text)
  if ersOn then ersBuf[#ersBuf + 1] = string.format('%.3f %s', os.clock(), text) end
end

local function ersStep(dt)
  local now = os.clock()
  if now - ersFlagCheck >= 1 then
    ersFlagCheck = now
    local ok, text = pcall(io.load, ersFlag, nil)
    local want = ok and text ~= nil
    if ersOn and not want then ersSave(); ersBuf = {}; ersChunk = ersChunk + 1; ersChunkStart = nil end
    ersOn = want
  end
  if not ersOn then return end
  ersAccum = ersAccum + dt
  if ersAccum < 0.04 then return end
  ersAccum = 0
  local okCar, car = pcall(ac.getCar, 0)
  if not okCar or not car then return end
  local f = {}
  for i, k in ipairs(ERS_FIELDS) do f[i] = ersRead(car, k) end
  ersBuf[#ersBuf + 1] = string.format('%.3f ', now) .. table.concat(f, ' ')
  ersChunkStart = ersChunkStart or now
  if now - ersChunkStart >= 20 then
    ersSave(); ersBuf = {}; ersChunk = ersChunk + 1; ersChunkStart = now; ersLastSave = now
  elseif now - ersLastSave >= 2 then
    ersSave(); ersLastSave = now      -- the open chunk is rewritten every 2 s, so closing the game loses at most 2 s
  end
end

local function fmt(v) return string.format('%.2f %.2f %.2f', v.x, v.y, v.z) end

local function dirtText(car)
  local w = car.wheels
  return string.format('%.3f,%.3f,%.3f,%.3f fuel %.2f core %.1f,%.1f,%.1f,%.1f opt %.1f psi %.2f,%.2f,%.2f,%.2f',
    w[0].tyreDirty, w[1].tyreDirty, w[2].tyreDirty, w[3].tyreDirty, car.fuel,
    w[0].tyreCoreTemperature, w[1].tyreCoreTemperature, w[2].tyreCoreTemperature, w[3].tyreCoreTemperature, w[0].tyreOptimumTemperature,
    w[0].tyrePressure, w[1].tyrePressure, w[2].tyrePressure, w[3].tyrePressure)
    .. string.format(' ers %.3f %.0fkJ deliv %s recov %s drs %s/%s gear %d',
    car.kersCharge or -1, car.kersCurrentKJ or -1, tostring(car.mgukDelivery), tostring(car.mgukRecovery),
    tostring(car.drsAvailable), tostring(car.drsActive), car.gear or -9)
    .. (function() local s = ac.getSim(); return string.format(' grip %.4f wind %.1f@%.0f', s.roadGrip or -1, s.windSpeedKmh or -1, s.windDirectionDeg or -1) end)()
end

local function teleport(pos, look, speed)
  -- setCarPosition faces the car opposite to `dir` (tested in game: passing car.look turned it
  -- around), so it gets -look; the velocity below stays along +look.
  local ok, err = pcall(physics.setCarPosition, 0, pos, vec3(-look.x, -look.y, -look.z))
  if not ok then return false, 'setCarPosition FAILED: ' .. tostring(err) end
  if speed and speed > 0 then
    local n = math.sqrt(look.x * look.x + look.y * look.y + look.z * look.z)
    if n <= 0 then return false, 'zero direction' end
    local v = vec3(look.x / n * speed, look.y / n * speed, look.z / n * speed)
    local ok2, err2 = pcall(physics.setCarVelocity, 0, v)
    if not ok2 then return false, 'setCarPosition OK, setCarVelocity FAILED: ' .. tostring(err2) end
    return true, string.format('teleported, released at %.0f m/s', speed)
  end
  return true, 'teleported (stopped)'
end

local function finishRequest(id, result)
  handled = handled + 1
  status = 'request ' .. id .. ': ' .. result
  local okSave, errSave = pcall(io.save, ackFile, id .. ' ' .. result)
  if not okSave then status = status .. ' | io.save FAILED: ' .. tostring(errSave) end
end

-- request.txt: one line "<id> <x> <y> <z> <dx> <dy> <dz> <speed_mps>"; a new id triggers one reset + teleport.
local function pollRequest()
  local ok, text = pcall(io.load, requestFile, nil)
  if not ok then status = 'io.load FAILED: ' .. tostring(text); return end
  if not text or text == '' or text == lastRequest then return end
  lastRequest = text
  local f = {}
  for w in text:gmatch('%S+') do f[#f + 1] = w end
  local id = f[1] or '?'
  local nums = {}
  for i = 2, 8 do nums[#nums + 1] = tonumber(f[i]) end
  if #nums ~= 7 then
    finishRequest(id, 'bad request: expected id + 7 numbers')
    return
  end
  local car = ac.getCar(0)
  local before = car and dirtText(car) or '?'
  local fuel = car and car.fuel or nil
  local okR, errR = pcall(physics.resetCarState, 0)
  if fuel then pcall(physics.setCarFuel, 0, fuel) end
  pending = {id = id, nums = nums, frames = 2,
             note = (okR and 'reset' or ('reset FAILED ' .. tostring(errR))) .. ' dirt_before ' .. before}
end

function windowMain(dt)
  local okCar, car = pcall(ac.getCar, 0)
  if not okCar or not car then
    ui.text('ac.getCar(0) FAILED: ' .. tostring(car))
    return
  end
  ui.text(string.format('Speed: %.1f km/h', car.speedKmh or -1))
  ui.text('Position: ' .. fmt(car.position))
  ui.text('Heading:  ' .. fmt(car.look))
  ui.text('Tyre dirt: ' .. dirtText(car))
  ui.separator()

  if ui.button('Save spot') then
    saved = {pos = vec3(car.position.x, car.position.y, car.position.z),
             dir = vec3(car.look.x, car.look.y, car.look.z)}
    status = 'saved: ' .. fmt(saved.pos)
    pcall(io.save, savedFile, fmt(saved.pos) .. ' ' .. fmt(saved.dir) .. ' 0')
  end
  if saved then
    if ui.button('Teleport to saved spot (stopped)') then
      local _, msg = teleport(saved.pos, saved.dir, 0)
      status = msg
    end
    if ui.button('Teleport to saved spot at 30 m/s') then
      local _, msg = teleport(saved.pos, saved.dir, 30)
      status = msg
    end
    ui.text('Saved: ' .. fmt(saved.pos))
  end
  ui.separator()
  ui.text('Status:')
  for i = 1, #status, 50 do ui.text(status:sub(i, i + 49)) end
  ui.text('Request file: request.txt in this app folder')
  ui.text(string.format('Requests handled: %d', handled))
  ui.text('ERS log: ' .. (ersOn and string.format('ON, chunk %d', ersChunk) or 'off (create ers_log_on.txt to start)'))
end

-- Called every frame by CSP whether or not the window is open: the training worker's requests are
-- answered within ~20 ms (plus two frames for the reset). The window only shows status.
function script.update(dt)
  local now = os.clock()
  ersStep(dt)
  if pending then
    pending.frames = pending.frames - 1
    if pending.frames <= 0 then
      local q = pending
      pending = nil
      local n = q.nums
      local good, msg = teleport(vec3(n[1], n[2], n[3]), vec3(n[4], n[5], n[6]), n[7])
      finishRequest(q.id, (good and 'ok ' or 'error ') .. msg .. ' | ' .. q.note)
      ersMark('TELEPORT ' .. q.id)
      checks[#checks + 1] = {id = q.id, t = now + 0.3}
    end
    return
  end
  for i = #checks, 1, -1 do
    if now >= checks[i].t then
      local car = ac.getCar(0)
      local prev = io.load(cleanLog, '') or ''
      pcall(io.save, cleanLog, prev .. checks[i].id .. ' dirt_after ' .. (car and dirtText(car) or '?') .. '\n')
      table.remove(checks, i)
    end
  end
  if now - pollAccum >= .02 then
    pollAccum = now
    pollRequest()
  end
end
