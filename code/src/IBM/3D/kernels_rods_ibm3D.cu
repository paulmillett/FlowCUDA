# include "kernels_rods_ibm3D.cuh"
# include "kernels_filaments_ibm3D.cuh"
# include <stdio.h>



// --------------------------------------------------------
// 1. Initialization Kernel: Sets up the PRNG state for each thread
// --------------------------------------------------------

__global__ void init_rand_kernel_IBM3D(
	curandState *state,
	unsigned long seed,
	int nRods)
{
    // Each thread gets same seed, a unique sequence number (i), and no offset
	int i = blockIdx.x*blockDim.x + threadIdx.x;
	if (i < nRods) curand_init(seed,i,0,&state[i]);
}



// --------------------------------------------------------
// IBM3D kernel to zero rod forces, torques, moment of
// inertia:
// --------------------------------------------------------

__global__ void zero_rod_forces_torques_moments_IBM3D(
	rod* rods,	
	int nRods)
{
	// define bead:
	int i = blockIdx.x*blockDim.x + threadIdx.x;		
	if (i < nRods) {
		rods[i].f = make_float3(0.0f,0.0f,0.0f);
		rods[i].t = make_float3(0.0f,0.0f,0.0f);
		rods[i].uf = make_float3(0.0f,0.0f,0.0f);
		rods[i].gradu.xx = 0.0;
		rods[i].gradu.xy = 0.0;
		rods[i].gradu.xz = 0.0;
		rods[i].gradu.yx = 0.0;
		rods[i].gradu.yy = 0.0;
		rods[i].gradu.yz = 0.0;
		rods[i].gradu.zx = 0.0;
		rods[i].gradu.zy = 0.0;
		rods[i].gradu.zz = 0.0;
		rods[i].wallContact = false;
		//rods[i].Ixx = 0.0;
		//rods[i].Iyy = 0.0;
		//rods[i].Izz = 0.0;
		//rods[i].Ixy = 0.0;
		//rods[i].Ixz = 0.0;
		//rods[i].Iyz = 0.0;
	}
}



// --------------------------------------------------------
// IBM3D kernel to zero bead forces:
// --------------------------------------------------------

__global__ void zero_bead_forces_IBM3D(
	beadrod* beads,	
	int nBeads)
{
	// define node:
	int i = blockIdx.x*blockDim.x + threadIdx.x;		
	if (i < nBeads) {
		beads[i].f = make_float3(0.0f,0.0f,0.0f);
	}
}



// --------------------------------------------------------
// IBM3D kernel to zero stresslet values:
// --------------------------------------------------------

__global__ void zero_stresslet_IBM3D(
	tensor* stresslet)
{
	// define node:
	int i = blockIdx.x*blockDim.x + threadIdx.x;		
	if (i < 1) {
		stresslet[i].xx = 0.0;
		stresslet[i].xy = 0.0;
		stresslet[i].xz = 0.0;
		stresslet[i].yx = 0.0;
		stresslet[i].yy = 0.0;
		stresslet[i].yz = 0.0;
		stresslet[i].zx = 0.0;
		stresslet[i].zy = 0.0;
		stresslet[i].zz = 0.0;		
	}
}



// --------------------------------------------------------
// IBM3D kernel to calculate rod orientation:
// --------------------------------------------------------

__global__ void set_rod_position_orientation_IBM3D(
	beadrod* beads,
	rod* rods,	
	int nRods)
{
	// define rod:
	int i = blockIdx.x*blockDim.x + threadIdx.x;		
	if (i < nRods) {
		int BH = rods[i].headBead;
		int BC = rods[i].centerBead;
		float3 orient = normalize(beads[BH].r - beads[BC].r);
		rods[i].r = beads[BC].r;
		rods[i].p = orient;
	}
}



// --------------------------------------------------------
// IBM3D enforce a maximum bead force:
// --------------------------------------------------------

__global__ void enforce_max_bead_force_IBM3D(
	beadrod* beads,
	float fmax,
	int nBeads)
{
	// define node:
	int i = blockIdx.x*blockDim.x + threadIdx.x;		
	if (i < nBeads) {
		float fi = length(beads[i].f);
		if (fi > fmax) beads[i].f *= (fmax/fi);
	}
}



// --------------------------------------------------------
// IBM3D enforce a maximum bead force:
// --------------------------------------------------------

__global__ void enforce_max_rod_force_torque_IBM3D(
	rod* rods,
	float fmax,
	float tmax,
	int nRods)
{
	// define node:
	int i = blockIdx.x*blockDim.x + threadIdx.x;		
	if (i < nRods) {
		float fi = length(rods[i].f);
		float ti = length(rods[i].t);
		if (fi > fmax) rods[i].f *= (fmax/fi);
		if (ti > tmax) rods[i].t *= (tmax/ti);
	}
}



// --------------------------------------------------------
// IBM3D bead update kernel:
// --------------------------------------------------------

__global__ void update_bead_positions_rods_IBM3D(
	beadrod* beads,
	rod* rods,
	float L0,
	float dt,	
	int nBeads)
{
	// define bead:
	int i = blockIdx.x*blockDim.x + threadIdx.x;		
	if (i < nBeads) {
		int rodID = beads[i].rodID;
		float offset = beads[i].centerOffset;  // float(rods[rodID].centerBead - i);
		beads[i].rm1 = beads[i].r;
		beads[i].r = rods[rodID].r + L0*offset*rods[rodID].p;	
	}
}



// --------------------------------------------------------
// IBM3D bead update kernel:
// --------------------------------------------------------

__global__ void update_bead_positions_rods_singlet_IBM3D(
	beadrod* beads,
	rod* rods,
	float dt,
	int nBeads)
{
	// define bead:
	int i = blockIdx.x*blockDim.x + threadIdx.x;		
	if (i < nBeads) {
		int rodID = beads[i].rodID;
		// use only for rods consisting of 1 bead:
		beads[i].rm1 = beads[i].r;
		beads[i].r = rods[rodID].r;
	}
}



// --------------------------------------------------------
// IBM3D bead update kernel:
// --------------------------------------------------------

__global__ void update_bead_velocity_rods_IBM3D(
	beadrod* beads,
	float3 Box,
	int3 pbcFlag,
	float dt,
	int nBeads)
{
	// define bead:
	int i = blockIdx.x*blockDim.x + threadIdx.x;		
	if (i < nBeads) {		
		float3 dr = beads[i].r - beads[i].rm1;
		dr -= roundf(dr/Box)*Box*pbcFlag;  // PBC's	
		beads[i].v = dr/dt;			
	}
}



// --------------------------------------------------------
// IBM3D bead update kernel:
// --------------------------------------------------------

__global__ void add_gravity_force_to_beads_IBM3D(
	beadrod* beads,
	float Fzgrav,
	int nBeads)
{
	// define bead:
	int i = blockIdx.x*blockDim.x + threadIdx.x;		
	if (i < nBeads) {		
		beads[i].f.x -= Fzgrav;			
	}
}



// --------------------------------------------------------
// IBM3D rod update kernel:
// --------------------------------------------------------

__global__ void update_rod_position_orientation_IBM3D(
	rod* rods,
	float dt,
	float fricT,
	float fricR,
	int nRods)
{
	// define rod:
	int i = blockIdx.x*blockDim.x + threadIdx.x;		
	if (i < nRods) {
		rods[i].r += dt*(rods[i].f)/fricT;
		rods[i].p += dt*(cross(rods[i].t,rods[i].p))/fricR;
		rods[i].p = normalize(rods[i].p);
	}
}



// --------------------------------------------------------
// IBM3D rod update kernel:
// --------------------------------------------------------

__global__ void update_rod_position_orientation_fluid_IBM3D(
	rod* rods,
	float dt,
	int nRods)
{
	// define rod:
	int i = blockIdx.x*blockDim.x + threadIdx.x;		
	if (i < nRods) {
				
		// mobility coefficients
		tensor ppT = dyadic(rods[i].p);
		tensor Imppt = identity() - ppT;
		tensor mobTensor = rods[i].mobPar*ppT + rods[i].mobPer*Imppt;
	
		// rod translation:	
		rods[i].v = rods[i].uf + mobTensor*rods[i].f;
		rods[i].r += dt*rods[i].v;
		
		// rod shape factor for rotation:
		float ar = rods[i].ar;
		if (ar > 5.0) ar = (1.24*ar)/sqrt(log(ar));  // correction factor for rods vs spheroids: Cox, JFM (1971) 45:625-657 
		float shape = (ar*ar - 1.0)/(ar*ar + 1.0);   // Bretherton constant
		
		// rod rotation:
		tensor E = 0.5*(rods[i].gradu + transpose(rods[i].gradu));
		tensor W = 0.5*(rods[i].gradu - transpose(rods[i].gradu));
		float3 fltor = Imppt*(shape*E + W)*rods[i].p;
		rods[i].p += dt*(fltor + rods[i].mobRot*cross(rods[i].t,rods[i].p));		
		rods[i].p = normalize(rods[i].p);
									
	}
}



// --------------------------------------------------------
// IBM3D rod update kernel:
// --------------------------------------------------------

__global__ void update_rod_position_orientation_no_fluid_IBM3D(
	rod* rods,
	float dt,
	int nRods)
{
	// define rod:
	int i = blockIdx.x*blockDim.x + threadIdx.x;		
	if (i < nRods) {
				
		// mobility coefficients
		tensor ppT = dyadic(rods[i].p);
		tensor Imppt = identity() - ppT;
		tensor mobTensor = rods[i].mobPar*ppT + rods[i].mobPer*Imppt;
				
		// rod translation:		
		rods[i].r += dt*(mobTensor*rods[i].f);
		
		// rod rotation:
		rods[i].p += dt*(rods[i].mobRot*cross(rods[i].t,rods[i].p));		
		rods[i].p = normalize(rods[i].p);
					
	}
}



// --------------------------------------------------------
// IBM3D bead update kernel:
// --------------------------------------------------------

__global__ void update_rod_position_fluid_IBM3D(
	rod* rods,
	float dt,
	float fricT,
	int nRods)
{
	// define rod:
	int i = blockIdx.x*blockDim.x + threadIdx.x;		
	if (i < nRods) {		
		// only update position (if nBeadsPerRod==1)
		rods[i].r += dt*(rods[i].uf + rods[i].f/fricT);
	}
}



// --------------------------------------------------------
// IBM3D kernel to assign rods in the backfill zone a set
// velocity (also zero their forces & torques):
// --------------------------------------------------------

__global__ void assign_velocity_to_backfill_rods_IBM3D(
	rod* rods,
	float ufx,
	int nRods)
{
	// define rod:
	int i = blockIdx.x*blockDim.x + threadIdx.x;		
	if (i < nRods) {
		// if rod is in backfill zone:
		if (rods[i].r.x < 0.0f) {
			rods[i].uf.x = ufx;
			rods[i].uf.y = 0.0;
			rods[i].uf.z = 0.0;
			rods[i].f = make_float3(0.0f);
			rods[i].t = make_float3(0.0f);
		}
	}
}



// --------------------------------------------------------
// IBM3D kernel to move rod back to inlet if too close to
// outlet:
// --------------------------------------------------------

__global__ void move_rod_back_to_inlet_IBM3D(
	rod* rods,
	float3 Box,
	float L0,
	float radI,
	float radO,
	int nBeadsPerRod,
	int nRods)
{
	// define rod:
	int i = blockIdx.x*blockDim.x + threadIdx.x;		
	if (i < nRods) {
		float Lrod = float(rods[i].nBeads-1)*L0;  //float(nBeadsPerRod-1)*L0;
		float offset = Lrod/2.0 + 1.0;
		// check if rod is too close to outlet (x-dir):
		if (rods[i].r.x > Box.x - offset) {			
			// assign new rod position and orientation
			const float ymid = (Box.y-1.0)/2.0;
			const float zmid = (Box.z-1.0)/2.0;
			float scale = radI/radO;
			rods[i].r.x = offset;
			rods[i].r.y = ymid + (rods[i].r.y - ymid)*scale;
			rods[i].r.z = zmid + (rods[i].r.z - zmid)*scale;
			//rods[i].p = make_float3(1.0,0.0,0.0);
		}			
	}
}



// --------------------------------------------------------
// IBM3D kernel to move rod back to inlet if too close to
// outlet:
// --------------------------------------------------------

__global__ void move_rod_back_to_inlet_random_IBM3D(
	rod* rods,
	float3 Box,
	float L0,
	float lenI,
	float radI,
	float radO,
	int nBeadsPerRod,
	int nRods,
	curandState* state)
{
	// define rod:
	int i = blockIdx.x*blockDim.x + threadIdx.x;		
	if (i < nRods) {
		
		float Lrod = float(rods[i].nBeads-1)*L0;  //float(nBeadsPerRod-1)*L0;
		float offset = Lrod/2.0 + 1.0;
		
		// check if rod is too close to outlet (x-dir):
		if (rods[i].r.x > Box.x - offset) {
			
			// Copy random state to local registers:
		    curandState localState = state[i];
			
			// find new rod position & orientation in loading zone:
			while (true) {
				
				// get random position in loading zone:
				float ran1 = curand_uniform(&localState);
				float ran2 = curand_uniform(&localState);
				float ran3 = curand_uniform(&localState);						
				float xpo = offset + ran1*(lenI - 2*offset);
				float rad = ran2*(radI);
				float ang = ran3*(2*M_PI);
				rods[i].r.x = xpo;
				rods[i].r.y = rad*cos(ang) + (Box.y-1.0)/2.0;
				rods[i].r.z = rad*sin(ang) + (Box.z-1.0)/2.0;
			
				// get random orientation:
				float ran4 = curand_uniform(&localState);
				float ran5 = curand_uniform(&localState);
				float phi = ran4*(2*M_PI);  // azimuthal angle
				float psi = 2.0*ran5 - 1.0; // random num from -1 to 1
				rods[i].p.x = sqrt(1.0-psi*psi)*cos(phi);
				rods[i].p.y = sqrt(1.0-psi*psi)*sin(phi);
				rods[i].p.z = psi;
						
				// radial position of rod head:
				float3 head = rods[i].r + offset*rods[i].p;		
				float ymid = (Box.y-1.0)/2.0;
				float zmid = (Box.z-1.0)/2.0;
				float hyi = head.y - ymid;  // distance to channel centerline
				float hzi = head.z - zmid;  // "                            "
				float hri = sqrt(hyi*hyi + hzi*hzi);
						
				// radial position of rod tail:
				float3 tail = rods[i].r - offset*rods[i].p;			
				float tyi = tail.y - ymid;  // distance to channel centerline
				float tzi = tail.z - zmid;  // "                            "
				float tri = sqrt(tyi*tyi + tzi*tzi);
				
				// if head and tail are inside the radial wall, then exit:
				if (hri < (radI-0.5) && tri < (radI-0.5)) break;
				
			}
			
			// update the 'nReset' value for this rod
			rods[i].nResets++;
			
			// save the final updated state back to global memory
		    state[i] = localState;
		}			
	}
}



// --------------------------------------------------------
// IBM3D kernel to sum the forces, torques, and moments of
// inertia for the rods:
// --------------------------------------------------------

__global__ void sum_rod_forces_torques_moments_IBM3D(
	beadrod* beads,
	rod* rods,
	int nBeadsPerRod,
	int nBeads)
{
	// define bead:
	int i = blockIdx.x*blockDim.x + threadIdx.x;		
	if (i < nBeads) {
		int rodID = beads[i].rodID;
		float3 com = beads[rods[rodID].centerBead].r;
		float3 ricom = beads[i].r - com;
		float3 force = beads[i].f;
		float3 torque = cross(ricom,beads[i].f);
		float nBeadsPerRodf = float(rods[rodID].nBeads);  // float(nBeadsPerRod);
		// add up forces
		atomicAdd(&rods[rodID].f.x, force.x);
		atomicAdd(&rods[rodID].f.y, force.y);
		atomicAdd(&rods[rodID].f.z, force.z);
		// add up torques
		atomicAdd(&rods[rodID].t.x, torque.x);
		atomicAdd(&rods[rodID].t.y, torque.y);
		atomicAdd(&rods[rodID].t.z, torque.z);
		// add up fluid velocities
		atomicAdd(&rods[rodID].uf.x, beads[i].uf.x/nBeadsPerRodf);
		atomicAdd(&rods[rodID].uf.y, beads[i].uf.y/nBeadsPerRodf);
		atomicAdd(&rods[rodID].uf.z, beads[i].uf.z/nBeadsPerRodf);
		// add up gradient of fluid velocities
		atomicAdd(&rods[rodID].gradu.xx, beads[i].gradu.xx/nBeadsPerRodf);	
		atomicAdd(&rods[rodID].gradu.xy, beads[i].gradu.xy/nBeadsPerRodf);	
		atomicAdd(&rods[rodID].gradu.xz, beads[i].gradu.xz/nBeadsPerRodf);	
		atomicAdd(&rods[rodID].gradu.yx, beads[i].gradu.yx/nBeadsPerRodf);	
		atomicAdd(&rods[rodID].gradu.yy, beads[i].gradu.yy/nBeadsPerRodf);	
		atomicAdd(&rods[rodID].gradu.yz, beads[i].gradu.yz/nBeadsPerRodf);	
		atomicAdd(&rods[rodID].gradu.zx, beads[i].gradu.zx/nBeadsPerRodf);	
		atomicAdd(&rods[rodID].gradu.zy, beads[i].gradu.zy/nBeadsPerRodf);	
		atomicAdd(&rods[rodID].gradu.zz, beads[i].gradu.zz/nBeadsPerRodf);		
		// add up moments
		//atomicAdd(&rods[rodID].Ixx, m*(ricom.y*ricom.y + ricom.z*ricom.z));
		//atomicAdd(&rods[rodID].Iyy, m*(ricom.x*ricom.x + ricom.z*ricom.z));
		//atomicAdd(&rods[rodID].Izz, m*(ricom.x*ricom.x + ricom.y*ricom.y));		
		//atomicAdd(&rods[rodID].Ixy, -m*(ricom.x*ricom.y));
		//atomicAdd(&rods[rodID].Ixz, -m*(ricom.x*ricom.z));
		//atomicAdd(&rods[rodID].Iyz, -m*(ricom.y*ricom.z));		
	}
}



// --------------------------------------------------------
// IBM3D kernel to sum the stresslet associated with all
// beads:
// --------------------------------------------------------

__global__ void sum_bead_rod_stresslet_IBM3D(
	beadrod* beads,
	rod* rods,
	tensor* stresslet,
	int nBeadsPerRod,
	int nBeads)
{
	// define bead:
	int i = blockIdx.x*blockDim.x + threadIdx.x;		
	if (i < nBeads) {
		int rodID = beads[i].rodID;
		float3 com = beads[rods[rodID].centerBead].r;
		float3 ricom = beads[i].r - com;
		float3 force = beads[i].f;
		//tensor sbead = 0.5*(dyadic(ricom,force) + dyadic(force,ricom));
		tensor sbead = dyadic(ricom,force);
		// add up stresslet:
		atomicAdd(&stresslet[0].xx,sbead.xx);
		atomicAdd(&stresslet[0].xy,sbead.xy);
		atomicAdd(&stresslet[0].xz,sbead.xz);
		atomicAdd(&stresslet[0].yx,sbead.yx);
		atomicAdd(&stresslet[0].yy,sbead.yy);
		atomicAdd(&stresslet[0].yz,sbead.yz);
		atomicAdd(&stresslet[0].zx,sbead.zx);
		atomicAdd(&stresslet[0].zy,sbead.zy);
		atomicAdd(&stresslet[0].zz,sbead.zz);
	}
}




// --------------------------------------------------------
// IBM3D kernel to unwrap bead coordinates.  Here, the
// beads of a rod are brought back close to the rod's 
// centerBead.  This is done to avoid complications with
// PBCs:
// --------------------------------------------------------

__global__ void unwrap_bead_coordinates_rods_IBM3D(
	beadrod* beads,
	rod* rods,
	float3 Box,
	int3 pbcFlag,
	int nBeads)
{
	// define node:
	int i = blockIdx.x*blockDim.x + threadIdx.x;		
	if (i < nBeads) {
		int f = beads[i].rodID;
		int j = rods[f].centerBead;
		float3 rij = beads[j].r - beads[i].r;
		float3 adjust = roundf(rij/Box)*Box*pbcFlag;
		beads[i].r = beads[i].r +  adjust;    // PBC's
		beads[i].rm1 = beads[i].rm1 + adjust; // PBC's	
	}
}



// --------------------------------------------------------
// IBM3D kernel to wrap bead coordinates for PBCs:
// --------------------------------------------------------

__global__ void wrap_bead_coordinates_IBM3D(
	beadrod* beads,
	float3 Box,
	int3 pbcFlag,
	int nBeads)
{
	// define node:
	int i = blockIdx.x*blockDim.x + threadIdx.x;		
	if (i < nBeads) {	
		float3 adjust = floorf(beads[i].r/Box)*Box*pbcFlag;
		beads[i].r = beads[i].r - adjust;      // PBC's
		beads[i].rm1 = beads[i].rm1 - adjust;  // PBC's 
	}
}



// --------------------------------------------------------
// IBM3D kernel to wrap bead coordinates for PBCs:
// --------------------------------------------------------

__global__ void wrap_rod_coordinates_IBM3D(
	rod* rods,
	float3 Box,
	int3 pbcFlag,
	int nRods)
{
	// define node:
	int i = blockIdx.x*blockDim.x + threadIdx.x;		
	if (i < nRods) {	
		rods[i].r = rods[i].r - floorf(rods[i].r/Box)*Box*pbcFlag;			
	}
}



// --------------------------------------------------------
// IBM3D kernel to calculate wall forces:
// --------------------------------------------------------

__global__ void bead_wall_forces_ydir_IBM3D(
	beadrod* beads,
	float3 Box,
	float repA,
	float repD,
	int nBeads)
{
	// define node:
	int i = blockIdx.x*blockDim.x + threadIdx.x;		
	if (i < nBeads) {
		const float d = repD;
		const float A = repA;
		const float yi = beads[i].r.y;
		// bottom wall
		if (yi < d) {
			const float force = A/pow(yi,2) - A/pow(d,2);
			beads[i].f.y += force;
			if (yi < 0.0001) beads[i].r.y = 0.0001;
		}
		// top wall
		else if (yi > (Box.y-1.0)-d) {
			const float bmyi = (Box.y-1.0) - yi;
			const float force = A/pow(bmyi,2) - A/pow(d,2);
			beads[i].f.y -= force;
			if (yi > Box.y-1.0001) beads[i].r.y = Box.y-1.0001;
		}
	}
}



// --------------------------------------------------------
// IBM3D kernel to calculate wall forces:
// --------------------------------------------------------

__global__ void bead_wall_forces_zdir_IBM3D(
	beadrod* beads,
	float3 Box,
	float repA,
	float repD,
	int nBeads)
{
	// define node:
	int i = blockIdx.x*blockDim.x + threadIdx.x;		
	if (i < nBeads) {
		const float d = repD;
		const float A = repA;
		const float zi = beads[i].r.z;
		// bottom wall
		if (zi < d) {
			const float force = A/pow(zi,2) - A/pow(d,2);
			beads[i].f.z += force;
			if (zi < 0.0001) beads[i].r.z = 0.0001;
		}
		// top wall
		else if (zi > (Box.z-1.0)-d) {
			const float bmzi = (Box.z-1.0) - zi;
			const float force = A/pow(bmzi,2) - A/pow(d,2);
			beads[i].f.z -= force;
			if (zi > Box.z-1.0001) beads[i].r.z = Box.z-1.0001;
		}
	}
}



// --------------------------------------------------------
// IBM3D kernel to calculate wall forces:
// --------------------------------------------------------

__global__ void bead_wall_forces_ydir_zdir_IBM3D(
	beadrod* beads,
	float3 Box,
	float repA,
	float repD,
	int nBeads)
{
	// define node:
	int i = blockIdx.x*blockDim.x + threadIdx.x;		
	if (i < nBeads) {
		const float d = repD;
		const float A = repA;
		const float yi = beads[i].r.y;
		const float zi = beads[i].r.z;
		// bottom wall
		if (yi < d) {
			const float force = A/pow(yi,2) - A/pow(d,2);
			beads[i].f.y += force;
			if (yi < 0.0001) beads[i].r.y = 0.0001;
		}
		// top wall
		else if (yi > (Box.y-1.0)-d) {
			const float bmyi = (Box.y-1.0) - yi;
			const float force = A/pow(bmyi,2) - A/pow(d,2);
			beads[i].f.y -= force;
			if (yi > Box.y-1.0001) beads[i].r.y = Box.y-1.0001;
		}
		// back wall
		if (zi < d) {
			const float force = A/pow(zi,2) - A/pow(d,2);
			beads[i].f.z += force;
			if (zi < 0.0001) beads[i].r.z = 0.0001;
		}
		// front wall
		else if (zi > (Box.z-1.0)-d) {
			const float bmzi = (Box.z-1.0) - zi;
			const float force = A/pow(bmzi,2) - A/pow(d,2);
			beads[i].f.z -= force;
			if (zi > Box.z-1.0001) beads[i].r.z = Box.z-1.0001;
		}
	}
}



// --------------------------------------------------------
// IBM3D kernel to calculate wall forces:
// --------------------------------------------------------

__global__ void bead_wall_forces_cylinder_IBM3D(
	beadrod* beads,
	float3 Box,
	float Rad,
	float repA,
	float repD,
	float fric,
	int nBeads)
{
	// define node:
	int i = blockIdx.x*blockDim.x + threadIdx.x;		
	if (i < nBeads) {
		const float d = repD;
		const float A = repA;
		const float ymid = (Box.y-1.0)/2.0;
		const float zmid = (Box.z-1.0)/2.0;
		const float yi = beads[i].r.y - ymid;  // distance to channel centerline
		const float zi = beads[i].r.z - zmid;  // "                            "
		const float ri = sqrt(yi*yi + zi*zi);
		// radial wall		
		if (ri > Rad - d) {
			// parabolic normal force:
			//const float bmri = Rad - ri;
			//const float force = A/pow(bmri,2) - A/pow(d,2);
			//beads[i].f.y -= force*(yi/ri);
			//beads[i].f.z -= force*(zi/ri);	
			
			// linear normal force:
			const float delta = (ri + d) - Rad;  // distance protruding into wall
			const float force = A*delta;
			beads[i].f.y -= force*(yi/ri);
			beads[i].f.z -= force*(zi/ri);
			
			// friction force:
			beads[i].f.x -= fric*force;	
		}				
	}
}



// --------------------------------------------------------
// IBM3D kernel to calculate wall forces (cone-shaped nozzle):
// --------------------------------------------------------

__global__ void bead_wall_forces_nozzle_IBM3D(
	beadrod* beads,
	rod* rods,
	float3 Box,
	float lenCyl,
	float radIn,
	float radOut,
	float repA,
	float repD,
	float fric_smooth,
	float fric_anchor,
	float lubforceMax,
	int nBeads)
{	
	// define node:
	int i = blockIdx.x*blockDim.x + threadIdx.x;		
	if (i < nBeads) {
		
		// -----------------------------------------------------
		// parameters & geometry:
		// -----------------------------------------------------
		
		const float d = repD;   // this should be = bead radius
		const float A = repA;
		const int rID = beads[i].rodID;
				
		// distance to channel centerline 
		const float ymid = (Box.y-1.0f)/2.0f;
		const float zmid = (Box.z-1.0f)/2.0f;
		const float yi = beads[i].r.y - ymid;  
		const float zi = beads[i].r.z - zmid;
		const float ri = sqrt(yi*yi + zi*zi);
		
		// nozzle half-angle alpha:
		const float dR = radIn - radOut;
		const float Lnoz = Box.x - lenCyl;
		const float inv_hyp = 1.0f / sqrtf(Lnoz*Lnoz + dR*dR);
		float cos_alpha = inv_hyp*Lnoz;
		float sin_alpha = inv_hyp*dR;
		if (beads[i].r.x < lenCyl) {   // if we're in the straight cylinder section
			cos_alpha = 1.0f;
			sin_alpha = 0.0f;
		}
		
		// nozzle radius at bead's position:
		float Rad = radIn;
		if (beads[i].r.x > lenCyl) Rad = radIn + (radOut - radIn)*(beads[i].r.x-lenCyl)/(Box.x-lenCyl);
		
		// distance from bead center to wall along direction normal to wall:
		const float gap = (Rad - ri)*cos_alpha - d;
		
		// -----------------------------------------------------	
		// lubrication force with wall
		// -----------------------------------------------------
		
		if (gap > 0.0f && gap < d) {
			
			// check if this rod is already contacting the wall, if not then 
			// calculate the lubrication force:
			
			if (rods[rID].wallContact==false) {
				
				// fluid kinematic viscosity:
				float nu = 0.1666666667f;
			
				// outward unit normal vector pointing into the wall:
				float3 n = make_float3(sin_alpha, cos_alpha*(yi/ri), cos_alpha*(zi/ri));			
			
				// normal lubrication force:
				float gapMax = d;
				float invgap = 1.0f/gap - 1.0f/gapMax;
				float velN = dot(beads[i].v,n);						
				float lubforceN = 6.0f*M_PI*nu*d*d*invgap*velN;
				float lubforceNmag = abs(lubforceN);
				if (lubforceNmag > lubforceMax) lubforceN *= (lubforceMax/lubforceNmag);
				beads[i].f -= lubforceN*n;
			
				// tangential lubrication force:
				float3 velT = beads[i].v - velN*n;
				float velTmag = length(velT);
				if (velTmag > 1.0e-9){
					float lubforceT = 6.0f*M_PI*nu*d*log(gapMax/gap)*velTmag;
					float lubforceTmag = abs(lubforceT);
					if (lubforceTmag > lubforceMax) lubforceT *= (lubforceMax/lubforceTmag);
					beads[i].f -= lubforceT*(velT/velTmag);
				}		
			}
			
		}
		
		// -----------------------------------------------------	
		// contact force with wall		
		// -----------------------------------------------------
		
		if (gap < 0.0f) {
						
			// spring-dashpot coefficients:
			const float kN = A;
			const float kT = kN;
			const float cN = 0.0706f*sqrtf(kN);  // assuming: coef. of rest = 0.6 and bead_mass = 0.0484			
			const float cT = 0.0706f*sqrtf(kT);  // assuming: coef. of rest = 0.6 and bead_mass = 0.0484
			
			// outward unit normal vector pointing into the wall:
			float3 n = make_float3(sin_alpha, cos_alpha*(yi/ri), cos_alpha*(zi/ri));		
						
			// linear normal force:			
			float velN = dot(beads[i].v,n);
			const float deltaN = abs(gap);
			const float forceN = kN*deltaN + cN*velN;
			beads[i].f -= forceN*n;		
			
			// tangential friction force:			
			float3 velT = beads[i].v - velN*n;
			float3 deltaT = beads[i].wallContactHist;
			deltaT += velT*1.0f;      // assume timestep dt = 1.0
			float3 forceT = kT*deltaT + cT*velT;
			float forceT_norm = length(forceT);
			
			// calculate orientation-dependent friction coefficient:
			float3 p = rods[rID].p;
			float pdotn = abs(dot(p,n));
			const float fric = fric_smooth + (fric_anchor - fric_smooth)*pdotn;
				
			// Coulomb friction: make sure tangential friction force
			// does not exceed max static friction:			
			float forceT_max = fric*forceN;
			if (forceT_norm > forceT_max && forceT_norm > 1.0e-9) {
				forceT = (forceT/forceT_norm)*forceT_max;
				deltaT = (forceT - cT * velT) / kT;
			}			
			
			// apply tangential force:
			beads[i].f -= forceT;
			beads[i].wallContactHist = deltaT;				
		}
		
		// no contact with wall
		else {
			// reset contact wall history:
			beads[i].wallContactHist = make_float3(0.0f);
		}		
					
	}
}



// --------------------------------------------------------
// IBM3D kernel to check if a rod is contacting a nozzle
// wall (this is done to turn off lubrication forces if 
// the rod is already in contact).
// --------------------------------------------------------

__global__ void check_if_rod_contacting_nozzle_IBM3D(
	beadrod* beads,
	rod* rods,
	float3 Box,
	float lenCyl,
	float radIn,
	float radOut,
	float repD,
	int nBeads)
{	
	// define node:
	int i = blockIdx.x*blockDim.x + threadIdx.x;		
	if (i < nBeads) {
		
		// this should be = bead radius
		const float d = repD;
		
		// distance to channel centerline 
		const float ymid = (Box.y-1.0f)/2.0f;
		const float zmid = (Box.z-1.0f)/2.0f;
		const float yi = beads[i].r.y - ymid;  
		const float zi = beads[i].r.z - zmid;
		const float ri = sqrt(yi*yi + zi*zi);
		
		// nozzle half-angle alpha:
		const float dR = radIn - radOut;
		const float Lnoz = Box.x - lenCyl;
		const float inv_hyp = 1.0f / sqrtf(Lnoz*Lnoz + dR*dR);
		float cos_alpha = inv_hyp*Lnoz;
		if (beads[i].r.x < lenCyl) {   // if we're in the straight cylinder section
			cos_alpha = 1.0f;
		}
		
		// nozzle radius at bead's position:
		float Rad = radIn;
		if (beads[i].r.x > lenCyl) Rad = radIn + (radOut - radIn)*(beads[i].r.x-lenCyl)/(Box.x-lenCyl);
		
		// distance from bead center to wall along direction normal to wall:
		const float gap = (Rad - ri)*cos_alpha - d;
		
		// if this bead is contacting the wall, the fiber is contacting the wall:
		if (gap < 0.0f) {
			const int rID = beads[i].rodID;
			rods[rID].wallContact = true;
		}
	}
}




// --------------------------------------------------------
// IBM3D kernel to calculate wall forces:
// --------------------------------------------------------

__global__ void push_beads_into_sphere_IBM3D(
	beadrod* beads,
	float xs,
	float ys,
	float zs,
	float rs,
	int nBeads)
{
	// define node:
	int i = blockIdx.x*blockDim.x + threadIdx.x;		
	if (i < nBeads) {
		float3 sphere = make_float3(xs,ys,zs);
		float3 ris = beads[i].r - sphere;
		float r = length(ris);
		if (r > (rs-1.5)) {
			ris /= r;
			beads[i].f -= 0.0005*ris;
		}
	}
}



// --------------------------------------------------------
// IBM3D kernel to calculate wall forces:
// --------------------------------------------------------

__global__ void push_beads_into_cylinder_IBM3D(
	beadrod* beads,
	float3 Box,
	float Rad,
	float repA,
	float repD,
	int nBeads)
{
	// define node:
	int i = blockIdx.x*blockDim.x + threadIdx.x;		
	if (i < nBeads) {
		const float d = repD;
		const float A = repA;
		const float ymid = (Box.y-1.0)/2.0;
		const float zmid = (Box.z-1.0)/2.0;
		const float yi = beads[i].r.y - ymid;  // distance to channel centerline
		const float zi = beads[i].r.z - zmid;  // "                            "
		const float ri = sqrt(yi*yi + zi*zi);
		// radial wall		
		if (ri > Rad - d) {
			const float outside_dist = ri - (Rad - d);
			const float force = 0.01*outside_dist;
			beads[i].f.y -= force*(yi/ri);
			beads[i].f.z -= force*(zi/ri);			
		}
	}
}



// --------------------------------------------------------
// IBM3D kernel to calculate wall forces:
// --------------------------------------------------------

__global__ void push_beads_into_duct_IBM3D(
	beadrod* beads,
	float3 Box,
	float repA,
	float repD,
	int nBeads)
{
	// define node:
	int i = blockIdx.x*blockDim.x + threadIdx.x;		
	if (i < nBeads) {
		const float d = repD;
		const float A = repA;
		const float yi = beads[i].r.y;
		const float zi = beads[i].r.z;
		// bottom wall
		if (yi < d) {
			const float outside_dist = d + (0.0 - yi);
			const float force = 0.01*outside_dist;
			beads[i].f.y += force;
		}
		// top wall
		else if (yi > Box.y-1.0-d) {
			const float outside_dist = yi - (Box.y-1.0-d);
			const float force = 0.01*outside_dist;
			beads[i].f.y -= force;
		}
		// back wall
		if (zi < d) {
			const float outside_dist = d + (0.0 - zi);
			const float force = 0.01*outside_dist;
			beads[i].f.z += force;
		}
		// front wall
		else if (zi > Box.z-1.0-d) {
			const float outside_dist = zi - (Box.z-1.0-d);
			const float force = 0.01*outside_dist;
			beads[i].f.z -= force;
		}
	}
}



// --------------------------------------------------------
// IBM3D kernel to calculate wall forces:
// --------------------------------------------------------

__global__ void push_beads_into_slit_IBM3D(
	beadrod* beads,
	float3 Box,
	float repA,
	float repD,
	int nBeads)
{
	// define node:
	int i = blockIdx.x*blockDim.x + threadIdx.x;		
	if (i < nBeads) {
		const float d = repD;
		const float A = repA;
		const float zi = beads[i].r.z;
		// bottom wall
		if (zi < d) {
			const float outside_dist = d + (0.0 - zi);
			const float force = 0.01*outside_dist;
			beads[i].f.z += force;
		}
		// top wall
		else if (zi > Box.z-1.0-d) {
			const float outside_dist = zi - (Box.z-1.0-d);
			const float force = 0.01*outside_dist;
			beads[i].f.z -= force;
		}
	}
}



// --------------------------------------------------------
// IBM3D kernel to calculate wall forces:
// --------------------------------------------------------

__global__ void push_beads_into_nozzle_IBM3D(
	beadrod* beads,
	float3 Box,
	float lenCyl,
	float radIn,
	float radOut,
	float repA,
	float repD,
	int nBeads)
{
	// define node:
	int i = blockIdx.x*blockDim.x + threadIdx.x;		
	if (i < nBeads) {
		const float d = repD;
		const float A = repA;
		const float ymid = (Box.y-1.0)/2.0;
		const float zmid = (Box.z-1.0)/2.0;
		const float yi = beads[i].r.y - ymid;  // distance to channel centerline
		const float zi = beads[i].r.z - zmid;  // "                            "
		const float ri = sqrt(yi*yi + zi*zi);
		
		// nozzle radius at bead's position:
		float Rad = radIn;
		if (beads[i].r.x > lenCyl) Rad = radIn + (radOut - radIn)*(beads[i].r.x-lenCyl)/(Box.x-lenCyl);
		
		// radial wall		
		if (ri > Rad - d) {
			const float outside_dist = ri - (Rad - d);
			const float force = 0.01*outside_dist;
			beads[i].f.y -= force*(yi/ri);
			beads[i].f.z -= force*(zi/ri);			
		}
	}
}



// --------------------------------------------------------
// IBM3D kernel to determine the hydrodynamic force at a 
// bead, then extrapolate it to the LBM lattice. 
// --------------------------------------------------------

__global__ void hydrodynamic_force_bead_rod_IBM3D(
	beadrod* beads,
	float* fxLBM,
	float* fyLBM,
	float* fzLBM,
	float* uLBM,
	float* vLBM,
	float* wLBM,
	float dt,
	int nBeadsPerRod,
	int Nx,
	int Ny,
	int Nz,
	int nBeads)
{
	// define node:
	int i = blockIdx.x*blockDim.x + threadIdx.x;		
	
	if (i < nBeads) {
			
		// --------------------------------------
		// find nearest LBM voxel (rounded down)
		// --------------------------------------
		
		int i0 = int(floor(beads[i].r.x));
		int j0 = int(floor(beads[i].r.y));
		int k0 = int(floor(beads[i].r.z));
		
		// --------------------------------------
		// only do this if bead is in LBM domain:
		// --------------------------------------
		
		if (i0 >= 0 && j0 >= 0 && k0 >= 0) {
			
			// --------------------------------------
			// loop over footprint to get 
			// interpolated LBM velocity:
			// --------------------------------------
				
			float vxLBMi = 0.0;
			float vyLBMi = 0.0;
			float vzLBMi = 0.0;
			
			for (int kk=k0; kk<=k0+1; kk++) {
				for (int jj=j0; jj<=j0+1; jj++) {
					for (int ii=i0; ii<=i0+1; ii++) {				
						int ndx = rod_voxel_ndx(ii,jj,kk,Nx,Ny,Nz);
						float rx = beads[i].r.x - float(ii);
						float ry = beads[i].r.y - float(jj);
						float rz = beads[i].r.z - float(kk);
						float del = (1.0-abs(rx))*(1.0-abs(ry))*(1.0-abs(rz));
						vxLBMi += del*uLBM[ndx];
						vyLBMi += del*vLBM[ndx];
						vzLBMi += del*wLBM[ndx];			
					}
				}
			}
				
			// --------------------------------------
			// calculate hydrodynamic forces 
			// --------------------------------------
			
			float bead_mass = 0.0484;  // assuming bead_radius = 0.25		
			float fx = bead_mass*(vxLBMi - beads[i].v.x)/dt;
			float fy = bead_mass*(vyLBMi - beads[i].v.y)/dt;
			float fz = bead_mass*(vzLBMi - beads[i].v.z)/dt;
						
			// --------------------------------------
			// distribute the !negative! of the 
			// hydrodynamic bead force to the LBM
			// fluid:
			// --------------------------------------
		
			for (int kk=k0; kk<=k0+1; kk++) {
				for (int jj=j0; jj<=j0+1; jj++) {
					for (int ii=i0; ii<=i0+1; ii++) {				
						int ndx = rod_voxel_ndx(ii,jj,kk,Nx,Ny,Nz);
						float rx = beads[i].r.x - float(ii);
						float ry = beads[i].r.y - float(jj);
						float rz = beads[i].r.z - float(kk);
						float del = (1.0-abs(rx))*(1.0-abs(ry))*(1.0-abs(rz));
						atomicAdd(&fxLBM[ndx],-del*fx);
						atomicAdd(&fyLBM[ndx],-del*fy);
						atomicAdd(&fzLBM[ndx],-del*fz);				
					}
				}
			}		
			
		}		
	}	
}



// --------------------------------------------------------
// IBM3D kernel to extrapolate the rod's force to the LBM
// lattice.  This is done by averaging the rod's force to
// every bead. 
// --------------------------------------------------------

__global__ void extrapolate_force_bead_rod_IBM3D(
	beadrod* beads,
	rod* rods,
	float* fxLBM,
	float* fyLBM,
	float* fzLBM,
	float3 Box,
	int3 pbcFlag,
	float L0,
	int nBeadsPerRod,
	int Nx,
	int Ny,
	int Nz,
	int nBeads)
{
	// define node:
	int i = blockIdx.x*blockDim.x + threadIdx.x;		
	
	if (i < nBeads) {
		
		// --------------------------------------
		// find the averaged rod force for each
		// bead
		// --------------------------------------
		
		int rodID = beads[i].rodID;
		float3 beadForce = rods[rodID].f/rods[rodID].nBeads;  //rods[rodID].f/nBeadsPerRod;
		
		// --------------------------------------
		// the rod torque is converted to a force
		// by calculating the force couple that
		// produces the same torque, assuming the
		// separation distance is 1/2 the rod length.
		// The force couple is then spread across
		// the rod
		// --------------------------------------
		
		/*
		float Lrod = float(rods[rodID].nBeads-1)*L0;  //float(nBeadsPerRod-1)*L0;
		float Lrod2 = Lrod/2.0;
		float3 FcoupleSep = Lrod2*rods[rodID].p;
		float3 Fcouple = cross(rods[rodID].t,FcoupleSep)/(Lrod2*Lrod2);
		float nBeadsPerRod2 = float(rods[rodID].nBeads-1)/2.0;  //float(nBeadsPerRod-1)/2.0;
		Fcouple /= nBeadsPerRod2;
		if (i > rods[rodID].centerBead) Fcouple *= -1.0;
		beadForce += Fcouple;
		*/
		
		// --------------------------------------
		// the rod torque is converted to a force
		// per bead that is linearly proportional
		// to the distance that the bead is from
		// the rod center: 
		// F^rot = (T x (X_k - X_com)) / SUM(|X-X_com|^2) 
		// --------------------------------------
		
		float denom = rods[rodID].J;  // L0*L0*nBeadsPerRod*(nBeadsPerRod*nBeadsPerRod - 1.0f)/12.0f;
		float3 rrel = beads[i].r - rods[rodID].r;
		rrel -= roundf(rrel/Box)*Box*pbcFlag;  // PBC's	
		float3 Frot = cross(rods[rodID].t,rrel)/denom;
		beadForce += Frot;		
		
		// --------------------------------------
		// find nearest LBM voxel (rounded down)
		// --------------------------------------
		
		int i0 = int(floor(beads[i].r.x));
		int j0 = int(floor(beads[i].r.y));
		int k0 = int(floor(beads[i].r.z));
		
		// --------------------------------------
		// loop over footprint (only if bead is in
		// LBM domain)
		// --------------------------------------
		
		if (i0 >= 0 && j0 >= 0 && k0 >= 0) {
		
			for (int kk=k0; kk<=k0+1; kk++) {
				for (int jj=j0; jj<=j0+1; jj++) {
					for (int ii=i0; ii<=i0+1; ii++) {				
						int ndx = rod_voxel_ndx(ii,jj,kk,Nx,Ny,Nz);
						float rx = beads[i].r.x - float(ii);
						float ry = beads[i].r.y - float(jj);
						float rz = beads[i].r.z - float(kk);
						float del = (1.0-abs(rx))*(1.0-abs(ry))*(1.0-abs(rz));
						atomicAdd(&fxLBM[ndx],del*beadForce.x);
						atomicAdd(&fyLBM[ndx],del*beadForce.y);
						atomicAdd(&fzLBM[ndx],del*beadForce.z);
					}
				}		
			}
			
		}	
	}	
}



// --------------------------------------------------------
// IBM3D kernel to interpolate the fluid velocity and 
// gradient of the fluid velocity at each bead position. 
// --------------------------------------------------------

__global__ void interpolate_gradient_of_velocity_bead_IBM3D(
	beadrod* beads,
	float* uLBM,
	float* vLBM,
	float* wLBM,
	int Nx,
	int Ny,
	int Nz,
	int nBeads)
{
	// define node:
	int i = blockIdx.x*blockDim.x + threadIdx.x;		
	
	if (i < nBeads) {
				
		// --------------------------------------
		// find nearest LBM voxel (rounded down)
		// --------------------------------------
		
		int i0 = int(floor(beads[i].r.x));
		int j0 = int(floor(beads[i].r.y));
		int k0 = int(floor(beads[i].r.z));
		
		// --------------------------------------
		// loop over footprint to get 
		// interpolated LBM velocity:
		// --------------------------------------
		
		if (i0 >= 0 && j0 >= 0 && k0 >= 0) {
			
			float dudx = 0.0;
			float dudy = 0.0;
			float dudz = 0.0;
			float dvdx = 0.0;
			float dvdy = 0.0;
			float dvdz = 0.0;
			float dwdx = 0.0;
			float dwdy = 0.0;
			float dwdz = 0.0;
			float uLBMi = 0.0;
			float vLBMi = 0.0;
			float wLBMi = 0.0;
		
			for (int kk=k0; kk<=k0+1; kk++) {
				for (int jj=j0; jj<=j0+1; jj++) {
					for (int ii=i0; ii<=i0+1; ii++) {				
						float rx = beads[i].r.x - float(ii);
						float ry = beads[i].r.y - float(jj);
						float rz = beads[i].r.z - float(kk);
						float del = (1.0-abs(rx))*(1.0-abs(ry))*(1.0-abs(rz));								
						dudx += del*x_deriv(ii,jj,kk,Nx,Ny,Nz,uLBM);
						dudy += del*y_deriv(ii,jj,kk,Nx,Ny,Nz,uLBM);
						dudz += del*z_deriv(ii,jj,kk,Nx,Ny,Nz,uLBM);
						dvdx += del*x_deriv(ii,jj,kk,Nx,Ny,Nz,vLBM);
						dvdy += del*y_deriv(ii,jj,kk,Nx,Ny,Nz,vLBM);
						dvdz += del*z_deriv(ii,jj,kk,Nx,Ny,Nz,vLBM);
						dwdx += del*x_deriv(ii,jj,kk,Nx,Ny,Nz,wLBM);
						dwdy += del*y_deriv(ii,jj,kk,Nx,Ny,Nz,wLBM);
						dwdz += del*z_deriv(ii,jj,kk,Nx,Ny,Nz,wLBM);
						int ndx = rod_voxel_ndx(ii,jj,kk,Nx,Ny,Nz);	
						uLBMi += del*uLBM[ndx];
						vLBMi += del*vLBM[ndx];
						wLBMi += del*wLBM[ndx];					
					}
				}
			}
			
			// --------------------------------------
			// assign grad(u) to bead
			// --------------------------------------
				
			beads[i].uf.x = uLBMi;
			beads[i].uf.y = vLBMi;
			beads[i].uf.z = wLBMi;
			beads[i].gradu.xx = dudx;
			beads[i].gradu.xy = dudy;
			beads[i].gradu.xz = dudz;
			beads[i].gradu.yx = dvdx;
			beads[i].gradu.yy = dvdy;
			beads[i].gradu.yz = dvdz;
			beads[i].gradu.zx = dwdx;
			beads[i].gradu.zy = dwdy;
			beads[i].gradu.zz = dwdz;
			
		}
		
		// --------------------------------------
		// if bead is outside LBM domain, assign
		// zeros to u and gradu:
		// --------------------------------------
			
		else {
			beads[i].uf.x = 0.0;
			beads[i].uf.y = 0.0;
			beads[i].uf.z = 0.0;
			beads[i].gradu.xx = 0.0;
			beads[i].gradu.xy = 0.0;
			beads[i].gradu.xz = 0.0;
			beads[i].gradu.yx = 0.0;
			beads[i].gradu.yy = 0.0;
			beads[i].gradu.yz = 0.0;
			beads[i].gradu.zx = 0.0;
			beads[i].gradu.zy = 0.0;
			beads[i].gradu.zz = 0.0;
		}						
	}	
}



// --------------------------------------------------------
// IBM3D kernel to build the cellMap array for radix sort:
// --------------------------------------------------------

__global__ void build_radix_cellMap_IBM3D(
	radixdata radix)
{
	// define cell:
	int i = blockIdx.x*blockDim.x + threadIdx.x;
	
	if (i < radix.nCells) {	
		// calculate cell's x,y,z coordinates:				
		int cellx = i/(radix.numCells.y*radix.numCells.z);
		int celly = (i/radix.numCells.z)%radix.numCells.y;
		int cellz = i%radix.numCells.z;
				
		// determine neighboring cells:		
		int cnt = 0;
		int offst = i*radix.nncells;		
		for (int cx = cellx-1; cx < cellx+2; cx++) {
			for (int cy = celly-1; cy < celly+2; cy++) {
				for (int cz = cellz-1; cz < cellz+2; cz++) {
					// do not include current bin
					if (cx==cellx && cy==celly && cz==cellz) continue;
					// cell index of neighbor (re-using the bin_index function)
					radix.cellMap[offst+cnt] = cell_index(cx,cy,cz,radix.numCells);
					// update counter
					cnt++;
				}
			}
		}		
	}	
}



// --------------------------------------------------------
// IBM3D kernel to find cellIDs for each bead for radix-sort:
// --------------------------------------------------------

__global__ void calculate_radix_cellIDs_per_bead_IBM3D(
	beadrod* beads,
	radixdata radix,
	float3 Box,
	int nBeads)
{
	// define bead:
	int i = blockIdx.x*blockDim.x + threadIdx.x;		
	if (i < nBeads) {
		/*	
		int cellID = int(floor(beads[i].r.x/radix.sizeCells))*radix.numCells.z*radix.numCells.y +  
			         int(floor(beads[i].r.y/radix.sizeCells))*radix.numCells.z +
		             int(floor(beads[i].r.z/radix.sizeCells));
		*/
		
		int cellID = int(floorf((beads[i].r.x / Box.x) * radix.numCells.x)) * radix.numCells.z * radix.numCells.y +
		             int(floorf((beads[i].r.y / Box.y) * radix.numCells.y)) * radix.numCells.z +
		             int(floorf((beads[i].r.z / Box.z) * radix.numCells.z));
		
		if (cellID < 0 || cellID > radix.nCells-1) cellID = radix.nCells;  // for beads in backfill zone
		radix.particleCellIDs[i] = cellID;
		radix.particleIndices[i] = i;			
	}
}



// --------------------------------------------------------
// IBM3D kernel to find the starting and ending indices
// for each cell block:
// --------------------------------------------------------

__global__ void calculate_radix_cell_offsets_IBM3D(
	beadrod* beads,
	radixdata radix,
	int nBeads)
{
	// define bead:
	int i = blockIdx.x*blockDim.x + threadIdx.x;		
	if (i < nBeads) {
		int cell = radix.particleCellIDs[i];  // this should be sorted
		// ignore out-of-bounds sentinel hash:
	    if (cell < 0 || cell >= radix.nCells) return;
		// find start and end index:
		if (i == 0 || cell != radix.particleCellIDs[i-1]) radix.cellStart[cell] = i;
		if (i == nBeads-1 || cell != radix.particleCellIDs[i+1]) radix.cellEnd[cell] = i+1;
	}
}



// --------------------------------------------------------
// IBM3D kernel to map bead indices after a re-order:
// --------------------------------------------------------

__global__ void update_new_bead_indices_IBM3D(
	radixdata radix,
	int nBeads)
{
	// define bead:
	int newIndex = blockIdx.x*blockDim.x + threadIdx.x;
	if (newIndex < nBeads) {
	    // Read which original bead ID was moved to 'newIndex'
	    int originalID = radix.particleIndices[newIndex];
	    // Write the mapping: originalID -> newIndex
		radix.newParticleIndices[originalID] = newIndex;		
	}
}



// --------------------------------------------------------
// IBM3D kernel to update the relevent bead indices stored
// by every rod:
// --------------------------------------------------------

__global__ void update_rod_bead_indices_IBM3D(
	rod* rods,
	radixdata radix,
	int nRods)
{
	// define rod:
	int i = blockIdx.x*blockDim.x + threadIdx.x;
	if (i < nRods) {
		// original bead indices:
		int originalheadBead = rods[i].headBead;
		int originaltailBead = rods[i].tailBead;
		int originalcenterBead = rods[i].centerBead;
		int originalindxB0 = rods[i].indxB0;				
		// new bead indices:
		rods[i].headBead = radix.newParticleIndices[originalheadBead];
		rods[i].tailBead = radix.newParticleIndices[originaltailBead];
		rods[i].centerBead = radix.newParticleIndices[originalcenterBead];
		rods[i].indxB0 = radix.newParticleIndices[originalindxB0];
	}
}



// --------------------------------------------------------
// IBM3D kernel to print out bead info after a reorder
// (just for debugging):
// --------------------------------------------------------

__global__ void check_bead_info_IBM3D(
	beadrod* beads,
	int bID)
{
	// define bead:
	int i = blockIdx.x*blockDim.x + threadIdx.x;		
	if (i == bID) {		
		printf("bead %i position = [%f, %f, %f] \n", i, beads[i].r.x, beads[i].r.y, beads[i].r.z);
		printf("bead %i rodID = %i \n", i, beads[i].rodID);			
	}
}



// --------------------------------------------------------
// IBM3D kernel to assign beads to bins:
// --------------------------------------------------------

__global__ void build_bin_lists_for_beads_IBM3D(
	beadrod* beads,
	bindata bins,
	float3 Box,
	int nBeads)
{
	// define bead:
	int i = blockIdx.x*blockDim.x + threadIdx.x;		
	if (i < nBeads) {		
		
		// -------------------------------
		// calculate bin ID:
		// -------------------------------
		
		if (beads[i].r.x < 0.0) return;
		
		/*
		int binID = int(floor(beads[i].r.x/bins.sizeBins))*bins.numBins.z*bins.numBins.y +  
			        int(floor(beads[i].r.y/bins.sizeBins))*bins.numBins.z +
		            int(floor(beads[i].r.z/bins.sizeBins));		
		*/
				
		int binID = int(floorf((beads[i].r.x / Box.x) * bins.numBins.x)) * bins.numBins.z * bins.numBins.y +
		            int(floorf((beads[i].r.y / Box.y) * bins.numBins.y)) * bins.numBins.z +
		            int(floorf((beads[i].r.z / Box.z) * bins.numBins.z));
				
		// -------------------------------
		// update the lists:
		// -------------------------------
		
		if (binID >= 0 && binID < bins.nBins-1) {
			atomicAdd(&bins.binOccupancy[binID],1);
			int offst = binID*bins.binMax;
			for (int k=offst; k<offst+bins.binMax; k++) {
				int flag = atomicCAS(&bins.binMembers[k],-1,i); 
				if (flag == -1) break;  
			}
		}
		
	}
}



// --------------------------------------------------------
// IBM3D kernel to calculate nonbonded bead interactions
// using the bin lists:
// --------------------------------------------------------

__global__ void nonbonded_bead_interactions_IBM3D(
	beadrod* beads,
	bindata bins,
	float repA,
	float repD,
	float lubforceMax,
	int nBeads,
	float3 Box,	
	int3 pbcFlag)
{
	// define bead:
	int i = blockIdx.x*blockDim.x + threadIdx.x;		
	if (i < nBeads) {		
		
		// -------------------------------
		// calculate bin ID:
		// -------------------------------
		/*
		int binID = int(floor(beads[i].r.x/bins.sizeBins))*bins.numBins.z*bins.numBins.y +  
			        int(floor(beads[i].r.y/bins.sizeBins))*bins.numBins.z +
		            int(floor(beads[i].r.z/bins.sizeBins));		
		*/
		
		int binID = int(floorf((beads[i].r.x / Box.x) * bins.numBins.x)) * bins.numBins.z * bins.numBins.y +
		            int(floorf((beads[i].r.y / Box.y) * bins.numBins.y)) * bins.numBins.z +
		            int(floorf((beads[i].r.z / Box.z) * bins.numBins.z));
		
		if (binID < 0 || binID > bins.nBins-1) return; 
		
		// -------------------------------
		// loop over beads in the same bin:
		// -------------------------------
				
		int offst = binID*bins.binMax;
		int occup = bins.binOccupancy[binID];
		if (occup > bins.binMax) {
			printf("occup = %i in Bin %i\n", occup, binID);
			occup = bins.binMax;
		}
								
		for (int k=offst; k<offst+occup; k++) {
			int j = bins.binMembers[k];
			if (i==j) continue;
			if (beads[i].rodID == beads[j].rodID) continue;
			pairwise_bead_interaction_forces(i,j,repA,repD,lubforceMax,beads,Box,pbcFlag);			
		}
		
		// -------------------------------
		// loop over neighboring bins:
		// -------------------------------
		
        for (int b=0; b<bins.nnbins; b++) {
            // get neighboring bin ID
			int naborbinID = bins.binMap[binID*bins.nnbins + b];
			offst = naborbinID*bins.binMax;
			occup = bins.binOccupancy[naborbinID];
			if (occup > bins.binMax) occup = bins.binMax;
			// loop over beads in this bin:
			for (int k=offst; k<offst+occup; k++) {
				int j = bins.binMembers[k];
				if (beads[i].rodID == beads[j].rodID) continue;				
				pairwise_bead_interaction_forces(i,j,repA,repD,lubforceMax,beads,Box,pbcFlag);			
			}
		}
				
	}
}



// --------------------------------------------------------
// IBM3D kernel to calculate nonbonded bead interactions
// using the bin lists:
// --------------------------------------------------------

__global__ void nonbonded_bead_interactions_with_friction_IBM3D(
	beadrod* beads,
	bindata bins,
	float repA,
	float repD,
	float lubforceMax,
	int nBeads,
	float3 Box,	
	int3 pbcFlag)
{
	// define bead:
	int i = blockIdx.x*blockDim.x + threadIdx.x;		
	if (i < nBeads) {		
		
		// -------------------------------
		// calculate bin ID:
		// -------------------------------
		/*
		int binID = int(floor(beads[i].r.x/bins.sizeBins))*bins.numBins.z*bins.numBins.y +  
			        int(floor(beads[i].r.y/bins.sizeBins))*bins.numBins.z +
		            int(floor(beads[i].r.z/bins.sizeBins));		
		*/
		
		int binID = int(floorf((beads[i].r.x / Box.x) * bins.numBins.x)) * bins.numBins.z * bins.numBins.y +
		            int(floorf((beads[i].r.y / Box.y) * bins.numBins.y)) * bins.numBins.z +
		            int(floorf((beads[i].r.z / Box.z) * bins.numBins.z));
		
		if (binID < 0 || binID > bins.nBins-1) return;
		
		// -------------------------------
		// loop over beads in the same bin:
		// -------------------------------
				
		int offst = binID*bins.binMax;
		int occup = bins.binOccupancy[binID];
		if (occup > bins.binMax) {
			printf("occup = %i in Bin %i\n", occup, binID);
			occup = bins.binMax;
		}
								
		for (int k=offst; k<offst+occup; k++) {
			int j = bins.binMembers[k];
			if (i==j) continue;
			if (beads[i].rodID == beads[j].rodID) continue;
			pairwise_bead_interaction_forces_with_friction(i,j,repA,repD,lubforceMax,beads,Box,pbcFlag);			
		}
		
		// -------------------------------
		// loop over neighboring bins:
		// -------------------------------
		
        for (int b=0; b<bins.nnbins; b++) {
            // get neighboring bin ID
			int naborbinID = bins.binMap[binID*bins.nnbins + b];
			offst = naborbinID*bins.binMax;
			occup = bins.binOccupancy[naborbinID];
			if (occup > bins.binMax) occup = bins.binMax;
			// loop over beads in this bin:
			for (int k=offst; k<offst+occup; k++) {
				int j = bins.binMembers[k];
				if (beads[i].rodID == beads[j].rodID) continue;				
				pairwise_bead_interaction_forces_with_friction(i,j,repA,repD,lubforceMax,beads,Box,pbcFlag);			
			}
		}
				
	}
}



// --------------------------------------------------------
// IBM3D kernel to calculate nonbonded bead interactions
// using the bin lists:
// --------------------------------------------------------

__global__ void nonbonded_bead_interactions_with_virial_IBM3D(
	beadrod* beads,
	tensor* stresslet,
	bindata bins,
	float repA,
	float repD,
	float lubforceMax,
	int nBeads,
	float3 Box,	
	int3 pbcFlag)
{
	// define bead:
	int i = blockIdx.x*blockDim.x + threadIdx.x;		
	if (i < nBeads) {		
		
		// -------------------------------
		// calculate bin ID:
		// -------------------------------
		/*
		int binID = int(floor(beads[i].r.x/bins.sizeBins))*bins.numBins.z*bins.numBins.y +  
			        int(floor(beads[i].r.y/bins.sizeBins))*bins.numBins.z +
		            int(floor(beads[i].r.z/bins.sizeBins));		
		*/
		
		int binID = int(floorf((beads[i].r.x / Box.x) * bins.numBins.x)) * bins.numBins.z * bins.numBins.y +
		            int(floorf((beads[i].r.y / Box.y) * bins.numBins.y)) * bins.numBins.z +
		            int(floorf((beads[i].r.z / Box.z) * bins.numBins.z));
		
		if (binID < 0 || binID > bins.nBins-1) return;
		
		// -------------------------------
		// loop over beads in the same bin:
		// -------------------------------
				
		int offst = binID*bins.binMax;
		int occup = bins.binOccupancy[binID];
		if (occup > bins.binMax) {
			printf("occup = %i in Bin %i\n", occup, binID);
			occup = bins.binMax;
		}
								
		for (int k=offst; k<offst+occup; k++) {
			int j = bins.binMembers[k];
			if (i==j) continue;
			if (beads[i].rodID == beads[j].rodID) continue;
			pairwise_bead_interaction_forces_virial(i,j,repA,repD,lubforceMax,beads,stresslet,Box,pbcFlag);			
		}
		
		// -------------------------------
		// loop over neighboring bins:
		// -------------------------------
		
        for (int b=0; b<bins.nnbins; b++) {
            // get neighboring bin ID
			int naborbinID = bins.binMap[binID*bins.nnbins + b];
			offst = naborbinID*bins.binMax;
			occup = bins.binOccupancy[naborbinID];
			if (occup > bins.binMax) occup = bins.binMax;
			// loop over beads in this bin:
			for (int k=offst; k<offst+occup; k++) {
				int j = bins.binMembers[k];
				if (beads[i].rodID == beads[j].rodID) continue;				
				pairwise_bead_interaction_forces_virial(i,j,repA,repD,lubforceMax,beads,stresslet,Box,pbcFlag);			
			}
		}
				
	}
}




// --------------------------------------------------------
// IBM3D kernel to calculate nonbonded bead interactions
// using the radix-sort lists:
// --------------------------------------------------------

__global__ void nonbonded_bead_interactions_with_friction_radix_IBM3D(
	beadrod* beads,
	radixdata radix,
	float repA,
	float repD,
	float lubforceMax,
	int nBeads,
	float3 Box,	
	int3 pbcFlag)
{
	// define bead:
	int i = blockIdx.x*blockDim.x + threadIdx.x;		
	if (i < nBeads) {		
		
		// -------------------------------
		// calculate cell ID:
		// -------------------------------
		/*
		int cellID = int(floor(beads[i].r.x/radix.sizeCells))*radix.numCells.z*radix.numCells.y +  
			         int(floor(beads[i].r.y/radix.sizeCells))*radix.numCells.z +
		             int(floor(beads[i].r.z/radix.sizeCells));	
		*/
		
		int cellID = int(floorf((beads[i].r.x / Box.x) * radix.numCells.x)) * radix.numCells.z * radix.numCells.y +
		             int(floorf((beads[i].r.y / Box.y) * radix.numCells.y)) * radix.numCells.z +
		             int(floorf((beads[i].r.z / Box.z) * radix.numCells.z));
				
		if (cellID < 0 || cellID > radix.nCells-1) return;
		
		// -------------------------------
		// loop over beads in the same cell:
		// -------------------------------
		
		int start = radix.cellStart[cellID];
		if (start != -1) {
			int end = radix.cellEnd[cellID];
			for (int k=start; k<end; k++) {
				int j = radix.particleIndices[k];
				if (j < 0 || j >= nBeads) continue;
				if (i==j) continue;
				if (beads[i].rodID == beads[j].rodID) continue;
				pairwise_bead_interaction_forces_with_friction(i,j,repA,repD,lubforceMax,beads,Box,pbcFlag);
			}
		}
				
		// -------------------------------
		// loop over neighboring cells:
		// -------------------------------
		
        for (int c=0; c<radix.nncells; c++) {
            // get neighboring cell ID
			int naborcellID = radix.cellMap[cellID*radix.nncells + c];
			int start = radix.cellStart[naborcellID];
			if (start != -1) {
				int end = radix.cellEnd[naborcellID];
				for (int k=start; k<end; k++) {
					int j = radix.particleIndices[k];
					if (j < 0 || j >= nBeads) continue;
					if (i==j) continue;
					if (beads[i].rodID == beads[j].rodID) continue;
					pairwise_bead_interaction_forces_with_friction(i,j,repA,repD,lubforceMax,beads,Box,pbcFlag);
				}
			}
		}
		
	}
}

















// **********************************************************************************************
// Miscellaneous kernels and functions
// **********************************************************************************************













// --------------------------------------------------------
// IBM3D kernel to calculate i-j lubrication force.  The 
// model comes from Ladd & Verberg, Journal of Statistical
// Physics, 104 (2001) 1191.  See Eq. (74).
// --------------------------------------------------------

__device__ inline void pairwise_bead_interaction_forces(
	const int i, 
	const int j,
	const float repA,
	const float repD,
	const float lubforceMax,
	beadrod* beads,
	float3 Box,
	int3 pbcFlag)
{
	float3 rij = beads[i].r - beads[j].r;
	rij -= roundf(rij/Box)*Box*pbcFlag;  // PBC's	
	const float r = length(rij);	
	const float Ri = 0.5*repD;  // bead radius
	const float Rj = 0.5*repD;  // bead radius 
	const float gapMax = 0.25;  //0.05;  // max gap for lubrication forces
	const float cutoff = Ri + Rj + gapMax;		
		
	// interaction range:
	if (r < cutoff) {			
		
		float3 uij = rij/r;
		float3 vij = beads[i].v - beads[j].v;
		
		// lubrication force:
		if (r > (Ri+Rj)) {
			
			const float nu = 0.1666666667;
			
			// normal lubrication force:
			float coeff = (Ri*Rj*Ri*Rj)/(Ri+Rj)/(Ri+Rj);
			float udotv = dot(uij,vij);
			float gap = r - Ri - Rj;
			if (gap < 0.001) gap = 0.001;
			float invgap = 1.0/gap - 1.0/gapMax;		
			float lubforce = -6.0*M_PI*nu*coeff*udotv*invgap;
			float lubforcemag = abs(lubforce);
			if (lubforcemag > lubforceMax) lubforce *= (lubforceMax/lubforcemag);
			beads[i].f += lubforce*(uij);
			
			// tangential lubrication force:
			float3 uTanij = vij - udotv*uij;  // tangential relative velocity
			float3 lubforceTan = -6.0*M_PI*nu*Ri*log(gapMax/gap)*uTanij;
			float lubforceTanmag = length(lubforceTan);
			if (lubforceTanmag > lubforceMax) lubforceTan *= (lubforceMax/lubforceTanmag);
			beads[i].f += lubforceTan;
							
		}
		
		// contact force:
		if (r < (Ri+Rj)) {
			// normal force
			float force = repA - (repA/repD)*r;
			beads[i].f += force*uij;						
		}
	}	
}



// --------------------------------------------------------
// IBM3D kernel to calculate i-j lubrication force.  The 
// model comes from Ladd & Verberg, Journal of Statistical
// Physics, 104 (2001) 1191.  See Eq. (74).
// --------------------------------------------------------

__device__ inline void pairwise_bead_interaction_forces_with_friction(
	const int i, 
	const int j,
	const float repA,
	const float repD,
	const float lubforceMax,
	beadrod* beads,
	float3 Box,
	int3 pbcFlag)
{
	float3 rij = beads[i].r - beads[j].r;
	rij -= roundf(rij/Box)*Box*pbcFlag;  // PBC's	
	const float r = length(rij);	
	const float Ri = 0.5f*repD;  // bead radius
	const float Rj = 0.5f*repD;  // bead radius 
	const float gapMax = 0.25f;  // 0.05 (max gap for lubrication forces)
	const float cutoff = Ri + Rj + gapMax;		
		
	// interaction range:
	if (r < cutoff) {			
		
		float3 uij = rij/r;
		float3 vij = beads[i].v - beads[j].v;
		float udotv = dot(uij,vij);
		
		// lubrication force:
		if (r > (Ri+Rj)) {
			
			const float nu = 0.1666666667f;
			
			// normal lubrication force:
			float coeff = (Ri*Rj*Ri*Rj)/(Ri+Rj)/(Ri+Rj);			
			float gap = r - Ri - Rj;
			if (gap < 0.001f) gap = 0.001f;
			float invgap = 1.0f/gap - 1.0f/gapMax;		
			float lubforce = -6.0f*M_PI*nu*coeff*udotv*invgap;
			float lubforcemag = abs(lubforce);
			if (lubforcemag > lubforceMax) lubforce *= (lubforceMax/lubforcemag);
			beads[i].f += lubforce*(uij);
			
			// tangential lubrication force:
			float3 uTanij = vij - udotv*uij;  // tangential relative velocity
			float3 lubforceTan = -6.0f*M_PI*nu*Ri*log(gapMax/gap)*uTanij;
			float lubforceTanmag = length(lubforceTan);
			if (lubforceTanmag > lubforceMax) lubforceTan *= (lubforceMax/lubforceTanmag);
			beads[i].f += lubforceTan;
			
		}
		
		// contact force:
		if (r < (Ri+Rj)) {
			
			// normal force
			const float cN = 0.1f*repA;
			const float forceN_elastic = repA - (repA/repD)*r;
			float forceN_damping = cN*udotv;
			if (forceN_damping < 0.0f) forceN_damping = 0.0;
			const float forceN = forceN_elastic + forceN_damping;
			beads[i].f += forceN*uij;
			
			// tangential (friction) force
			const float dt = 1.0f;  // assumed time step
			float3 uTij = (vij - udotv*uij)*dt;
			float deltaT = length(uTij);	
			if (deltaT > 0.0f) {
				const float kT = repA;
				const float fric = 0.5f;
				float forceT = min(kT*deltaT,fric*forceN);
				beads[i].f -= forceT*(uTij/deltaT);		
			}
			
		}
	}	
}



// --------------------------------------------------------
// IBM3D kernel to calculate i-j lubrication force.  The 
// model comes from Ladd & Verberg, Journal of Statistical
// Physics, 104 (2001) 1191.  See Eq. (74).
// --------------------------------------------------------

__device__ inline void pairwise_bead_interaction_forces_virial(
	const int i, 
	const int j,
	const float repA,
	const float repD,
	const float lubforceMax,
	beadrod* beads,
	tensor* stresslet,
	float3 Box,
	int3 pbcFlag)
{
	float3 rij = beads[i].r - beads[j].r;
	rij -= roundf(rij/Box)*Box*pbcFlag;  // PBC's	
	const float r = length(rij);	
	const float Ri = 0.5*repD;  // bead radius
	const float Rj = 0.5*repD;  // bead radius 
	const float gapMax = 0.25;  //0.05;  // max gap for lubrication forces
	const float cutoff = Ri + Rj + gapMax;		
		
	// interaction range:
	if (r < cutoff) {			
		
		float3 uij = rij/r;
		float3 vij = beads[i].v - beads[j].v;
		
		// lubrication force:
		if (r > (Ri+Rj)) {
			const float nu = 0.1666666667;
			float coeff = (Ri*Rj*Ri*Rj)/(Ri+Rj)/(Ri+Rj);
			float udotv = dot(uij,vij);
			float gap = r - Ri - Rj;
			if (gap < 0.001) gap = 0.001;
			float invgap = 1.0/gap - 1.0/gapMax;		
			float lubforce = -6.0*M_PI*nu*coeff*udotv*invgap;
			// ensure lubforce is not too large:
			float lubforcemag = abs(lubforce);
			if (lubforcemag > lubforceMax) lubforce *= (lubforceMax/lubforcemag);
			float3 force = lubforce*uij;
			beads[i].f += force;
			// add up stresslet:
			tensor sbead = dyadic(rij,force);
			atomicAdd(&stresslet[0].xx,sbead.xx);
			atomicAdd(&stresslet[0].xy,sbead.xy);
			atomicAdd(&stresslet[0].xz,sbead.xz);
			atomicAdd(&stresslet[0].yx,sbead.yx);
			atomicAdd(&stresslet[0].yy,sbead.yy);
			atomicAdd(&stresslet[0].yz,sbead.yz);
			atomicAdd(&stresslet[0].zx,sbead.zx);
			atomicAdd(&stresslet[0].zy,sbead.zy);
			atomicAdd(&stresslet[0].zz,sbead.zz);
		}
		
		// contact force:
		if (r < (Ri+Rj)) {
			// normal force
			float contactforce = repA - (repA/repD)*r;
			float3 force = contactforce*uij;
			beads[i].f += force;	
			// add up stresslet:
			tensor sbead = dyadic(rij,force);
			atomicAdd(&stresslet[0].xx,sbead.xx);
			atomicAdd(&stresslet[0].xy,sbead.xy);
			atomicAdd(&stresslet[0].xz,sbead.xz);
			atomicAdd(&stresslet[0].yx,sbead.yx);
			atomicAdd(&stresslet[0].yy,sbead.yy);
			atomicAdd(&stresslet[0].yz,sbead.yz);
			atomicAdd(&stresslet[0].zx,sbead.zx);
			atomicAdd(&stresslet[0].zy,sbead.zy);
			atomicAdd(&stresslet[0].zz,sbead.zz);					
		}
	}	
}



// --------------------------------------------------------
// IBM3D kernel to x-derivative of velocity field
// --------------------------------------------------------

__device__ inline float x_deriv(
	const int i,
	const int j,
	const int k,  
	const int Nx,
	const int Ny,
	const int Nz,
	float* u)
{
	int ndx_plus = rod_voxel_ndx(i+1,j,k,Nx,Ny,Nz);
	int ndx_down = rod_voxel_ndx(i-1,j,k,Nx,Ny,Nz);
	return (u[ndx_plus] - u[ndx_down])/2.0;  // assume dx=1
}



// --------------------------------------------------------
// IBM3D kernel to y-derivative of velocity field
// --------------------------------------------------------

__device__ inline float y_deriv(
	const int i,
	const int j,
	const int k,  
	const int Nx,
	const int Ny,
	const int Nz,
	float* u)
{
	int ndx_plus = rod_voxel_ndx(i,j+1,k,Nx,Ny,Nz);
	int ndx_down = rod_voxel_ndx(i,j-1,k,Nx,Ny,Nz);
	return (u[ndx_plus] - u[ndx_down])/2.0;  // assume dx=1
}



// --------------------------------------------------------
// IBM3D kernel to z-derivative of velocity field
// --------------------------------------------------------

__device__ inline float z_deriv(
	const int i,
	const int j,
	const int k,  
	const int Nx,
	const int Ny,
	const int Nz,
	float* u)
{
	int ndx_plus = rod_voxel_ndx(i,j,k+1,Nx,Ny,Nz);
	int ndx_down = rod_voxel_ndx(i,j,k-1,Nx,Ny,Nz);
	return (u[ndx_plus] - u[ndx_down])/2.0;  // assume dx=1
}



// --------------------------------------------------------
// IBM3D kernel to determine 1D index from 3D indices:
// --------------------------------------------------------

__device__ inline int rod_voxel_ndx(
	int i,
	int j,
	int k,
	int Nx,
	int Ny,
	int Nz)
{
    if (i < 0) i += Nx;
    if (i >= Nx) i -= Nx;
    if (j < 0) j += Ny;
    if (j >= Ny) j -= Ny;
    if (k < 0) k += Nz;
    if (k >= Nz) k -= Nz;
    return k*Nx*Ny + j*Nx + i;	
}



// --------------------------------------------------------
// IBM3D kernel to radix cell ID:
// --------------------------------------------------------

__device__ inline int cell_index(
	int i, 
	int j,
	int k, 
	const int3 size)
{
    if (i < 0) i += size.x;
    if (i >= size.x) i -= size.x;
    if (j < 0) j += size.y;
    if (j >= size.y) j -= size.y;
    if (k < 0) k += size.z;
    if (k >= size.z) k -= size.z;
    return i*size.z*size.y + j*size.z + k;
}



// --------------------------------------------------------
// IBM3D kernel to solve for angular acceleration by
// solving [I][a]=[T], which is a 3x3 matrix problem
// --------------------------------------------------------
/*
__device__ inline float3 solve_angular_acceleration(
	const float Ixx,
	const float Iyy,
	const float Izz,
	const float Ixy,
	const float Ixz,
	const float Iyz,
	const float3 t)
{	
	// first, set up coefficient matrix, which includes moments of inertia and torques:
	float coeff[3][4] = { {Ixx,Ixy,Ixz,t.x}, {Ixy,Iyy,Iyz,t.y}, {Ixz,Iyz,Izz,t.z} };
	
    // matrix d using coeff as given in cramer's rule
    float d[3][3] = {
        { coeff[0][0], coeff[0][1], coeff[0][2] },
        { coeff[1][0], coeff[1][1], coeff[1][2] },
        { coeff[2][0], coeff[2][1], coeff[2][2] },
    };
    // matrix d1 using coeff as given in cramer's rule
    float d1[3][3] = {
        { coeff[0][3], coeff[0][1], coeff[0][2] },
        { coeff[1][3], coeff[1][1], coeff[1][2] },
        { coeff[2][3], coeff[2][1], coeff[2][2] },
    };
    // matrix d2 using coeff as given in cramer's rule
    float d2[3][3] = {
        { coeff[0][0], coeff[0][3], coeff[0][2] },
        { coeff[1][0], coeff[1][3], coeff[1][2] },
        { coeff[2][0], coeff[2][3], coeff[2][2] },
    };
    // matrix d3 using coeff as given in cramer's rule
    float d3[3][3] = {
        { coeff[0][0], coeff[0][1], coeff[0][3] },
        { coeff[1][0], coeff[1][1], coeff[1][3] },
        { coeff[2][0], coeff[2][1], coeff[2][3] },
    };
	
    // calculating determinant of matrices d, d1, d2, d3
    float D  = determinantOfMatrix(d);
    float D1 = determinantOfMatrix(d1);
    float D2 = determinantOfMatrix(d2);
    float D3 = determinantOfMatrix(d3);
	
	// angular accelerations:
	float aa_x = D1/D;
	float aa_y = D2/D;
	float aa_z = D3/D;
	
	// if rod is alligned along a main axis, 
	// correct the ang. accel. to zero:
	if (Ixx == 0.0f) {
		aa_x = 0.0;
		aa_y = t.y/Iyy;
		aa_z = t.z/Izz;
	}
	if (Iyy == 0.0f) {
		aa_x = t.x/Ixx;
		aa_y = 0.0;
		aa_z = t.z/Izz;
	}
	if (Izz == 0.0f) {
		aa_x = t.x/Ixx;
		aa_y = t.y/Iyy;
		aa_z = 0.0;
	}
	
	return make_float3(aa_x,aa_y,aa_z);
}



// --------------------------------------------------------
// IBM3D kernel to find determinant of 3x3 matrix:
// --------------------------------------------------------

__device__ inline float determinantOfMatrix(float mat[3][3])
{
    float ans = mat[0][0] * (mat[1][1] * mat[2][2] - mat[2][1] * mat[1][2]) -
		        mat[0][1] * (mat[1][0] * mat[2][2] - mat[1][2] * mat[2][0]) + 
                mat[0][2] * (mat[1][0] * mat[2][1] - mat[1][1] * mat[2][0]);
    return ans;
}
*/







